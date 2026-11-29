import os
import sys
import unittest
from unittest.mock import MagicMock, patch
import tempfile
import shutil

# Ensure api directory is in sys.path
sys.path.insert(0, os.path.dirname(__file__))

import ingest
from embeddings import EmbeddingLimitException, get_embedding_batch_size
from langchain_core.documents import Document


class TestIngestLogic(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.old_chroma_path = ingest.CHROMA_PATH
        ingest.CHROMA_PATH = self.test_dir

    def tearDown(self):
        ingest.CHROMA_PATH = self.old_chroma_path
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_chunking_config(self):
        """Test Requirement 1: Chunk size 1000-1500, overlap 150."""
        self.assertTrue(1000 <= ingest.CHUNK_SIZE <= 1500)
        self.assertEqual(ingest.CHUNK_OVERLAP, 150)

    @patch("ingest.PyMuPDFLoader")
    @patch("ingest.get_active_embeddings")
    def test_exceed_300_chunks_rejected_before_embedding(self, mock_get_embed, mock_loader_cls):
        """Test Requirement 4: Reject PDF > 300 chunks before embedding."""
        mock_loader = MagicMock()
        mock_loader.load.return_value = [
            Document(page_content="A" * 2000, metadata={"page": i, "source": "dummy.pdf"})
            for i in range(350)
        ]
        mock_loader_cls.return_value = mock_loader

        mock_embed = MagicMock()
        mock_get_embed.return_value = mock_embed

        with self.assertRaises(ValueError) as ctx:
            ingest.ingest_pdf("dummy.pdf", "test_session")
        self.assertIn("exceeds the 300 chunks limit", str(ctx.exception))
        mock_embed.embed_documents.assert_not_called()

    @patch("ingest.PyMuPDFLoader")
    @patch("ingest.get_active_embeddings")
    def test_sha256_skip_cached_chunks_huggingface(self, mock_get_embed, mock_loader_cls):
        """Test Requirement 5: Hash each chunk (sha256) and skip chunks already embedded (Hugging Face 384-dim)."""
        mock_loader = MagicMock()
        mock_loader.load.return_value = [
            Document(page_content="This is sample document content for chunk 1.", metadata={"page": 0, "source": "test.pdf"}),
            Document(page_content="This is sample document content for chunk 2.", metadata={"page": 1, "source": "test.pdf"})
        ]
        mock_loader_cls.return_value = mock_loader

        mock_embed = MagicMock()
        mock_embed.embed_documents.return_value = [[0.2] * 384]
        mock_get_embed.return_value = mock_embed

        # Pre-seed cache with 384-dim embedding for chunk 1
        h1 = ingest.compute_chunk_hash("This is sample document content for chunk 1.")
        ingest.init_embedding_cache()
        ingest.save_chunk_embeddings_to_cache({h1: [0.1] * 384})

        with patch.dict(os.environ, {"EMBEDDING_PROVIDER": "huggingface"}):
            count = ingest.ingest_pdf("test.pdf", "test_session_1")
            self.assertGreater(count, 0)
            mock_embed.embed_documents.assert_called_once()
            called_texts = mock_embed.embed_documents.call_args[0][0]
            self.assertEqual(len(called_texts), 1)
            self.assertIn("chunk 2", called_texts[0])

        # Now re-upload the same PDF: should make ZERO embed calls!
        mock_embed.reset_mock()
        with patch.dict(os.environ, {"EMBEDDING_PROVIDER": "huggingface"}):
            count2 = ingest.ingest_pdf("test.pdf", "test_session_2")
            self.assertEqual(count, count2)
            mock_embed.embed_documents.assert_not_called()

    @patch("ingest.PyMuPDFLoader")
    @patch("ingest.get_active_embeddings")
    def test_no_retries_on_429_huggingface(self, mock_get_embed, mock_loader_cls):
        """Test Requirement 4: On 429 or credit errors, don't retry; show 'Embedding limit reached, try again later.'"""
        mock_loader = MagicMock()
        mock_loader.load.return_value = [
            Document(page_content="Some content to embed.", metadata={"page": 0, "source": "test.pdf"})
        ]
        mock_loader_cls.return_value = mock_loader

        mock_embed = MagicMock()
        mock_embed.embed_documents.side_effect = Exception("429 Client Error: Too Many Requests for url: https://router.huggingface.co/hf-inference/models/sentence-transformers/all-MiniLM-L6-v2")
        mock_get_embed.return_value = mock_embed

        with patch.dict(os.environ, {"EMBEDDING_PROVIDER": "huggingface"}):
            with self.assertRaises(EmbeddingLimitException) as ctx:
                ingest.ingest_pdf("test.pdf", "test_session_429_hf")
            
            # Stopped immediately, exactly 1 call, no retries
            self.assertEqual(mock_embed.embed_documents.call_count, 1)
            self.assertEqual(str(ctx.exception), "Embedding limit reached, try again later.")

    @patch("ingest.PyMuPDFLoader")
    @patch("ingest.get_active_embeddings")
    def test_no_retries_on_429_gemini(self, mock_get_embed, mock_loader_cls):
        """Test Gemini error message: 'Gemini limit reached. Please try again in a minute.'"""
        mock_loader = MagicMock()
        mock_loader.load.return_value = [
            Document(page_content="Some content to embed.", metadata={"page": 0, "source": "test.pdf"})
        ]
        mock_loader_cls.return_value = mock_loader

        mock_embed = MagicMock()
        mock_embed.embed_documents.side_effect = Exception("429 Resource has been exhausted (e.g. check quota).")
        mock_get_embed.return_value = mock_embed

        with patch.dict(os.environ, {"EMBEDDING_PROVIDER": "gemini"}):
            with self.assertRaises(EmbeddingLimitException) as ctx:
                ingest.ingest_pdf("test.pdf", "test_session_429_gemini")
            
            self.assertEqual(mock_embed.embed_documents.call_count, 1)
            self.assertEqual(str(ctx.exception), "Gemini limit reached. Please try again in a minute.")

    @patch("ingest.PyMuPDFLoader")
    @patch("ingest.get_active_embeddings")
    @patch("time.sleep")
    def test_multi_batch_and_progress_huggingface(self, mock_sleep, mock_get_embed, mock_loader_cls):
        """Test batches of up to 32 for Hugging Face, progress reporting."""
        mock_loader = MagicMock()
        docs = [
            Document(page_content=f"Unique chunk number {i} text content for testing HF batching.", metadata={"page": i, "source": "test.pdf"})
            for i in range(70)
        ]
        mock_loader.load.return_value = docs
        mock_loader_cls.return_value = mock_loader

        mock_embed = MagicMock()
        mock_embed.embed_documents.side_effect = lambda texts: [[0.1] * 384 for _ in texts]
        mock_get_embed.return_value = mock_embed

        progress_reports = []
        def on_progress(msg: str):
            progress_reports.append(msg)

        with patch.dict(os.environ, {"EMBEDDING_PROVIDER": "huggingface"}):
            count = ingest.ingest_pdf("test.pdf", "test_session_multi_hf", progress_callback=on_progress)
            self.assertEqual(count, 70)
            
            # Batch 1 (32) + Batch 2 (32) + Batch 3 (6) = 3 calls
            self.assertEqual(mock_embed.embed_documents.call_count, 3)
            self.assertEqual(len(mock_embed.embed_documents.call_args_list[0][0][0]), 32)
            self.assertEqual(len(mock_embed.embed_documents.call_args_list[1][0][0]), 32)
            self.assertEqual(len(mock_embed.embed_documents.call_args_list[2][0][0]), 6)

            # Check progress messages
            self.assertTrue(any("Embedding 32/70..." in p for p in progress_reports))
            self.assertTrue(any("Embedding 64/70..." in p for p in progress_reports))
            self.assertTrue(any("Embedding 70/70..." in p for p in progress_reports))

    @patch("ingest.PyMuPDFLoader")
    @patch("ingest.get_active_embeddings")
    @patch("time.sleep")
    def test_small_pdf_no_sleep(self, mock_sleep, mock_get_embed, mock_loader_cls):
        """Test small PDFs (<= batch size) make no sleep call."""
        mock_loader = MagicMock()
        docs = [
            Document(page_content=f"Small doc chunk {i}", metadata={"page": i, "source": "test.pdf"})
            for i in range(20)
        ]
        mock_loader.load.return_value = docs
        mock_loader_cls.return_value = mock_loader

        mock_embed = MagicMock()
        mock_embed.embed_documents.side_effect = lambda texts: [[0.1] * 384 for _ in texts]
        mock_get_embed.return_value = mock_embed

        with patch.dict(os.environ, {"EMBEDDING_PROVIDER": "huggingface"}):
            count = ingest.ingest_pdf("test.pdf", "test_session_small")
            self.assertEqual(count, 20)
            self.assertEqual(mock_embed.embed_documents.call_count, 1)
            mock_sleep.assert_not_called()


if __name__ == "__main__":
    unittest.main()
