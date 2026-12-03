"use client";
import { useState, useRef, useEffect } from "react";
import axios from "axios";
import Link from "next/link";

const API = "/api";

interface Source {
  page: number;
  source: string;
}

interface Message {
  role: "user" | "assistant";
  content: string;
  sources?: Source[];
  model?: string;
}

type BlockType = 'paragraph' | 'list' | 'header' | 'space' | 'fallback_notice';

interface ListItem {
  text: string;
  indent: number;
  isOrdered: boolean;
}

interface Block {
  type: BlockType;
  level?: number;
  content?: string;
  items?: ListItem[];
}

const parseMarkdown = (text: string): Block[] => {
  let processedText = text;
  const blocks: Block[] = [];
  
  // Extract fallback notice if present
  const noticeMatch = processedText.match(/\[NO_DOC_CONTEXT\]([\s\S]*?)\[\/NO_DOC_CONTEXT\]/);
  if (noticeMatch) {
    blocks.push({
      type: 'fallback_notice',
      content: noticeMatch[1].trim()
    });
    processedText = processedText.replace(/\[NO_DOC_CONTEXT\]([\s\S]*?)\[\/NO_DOC_CONTEXT\]/, "").trim();
  }

  const lines = processedText.split("\n");
  let currentList: Block | null = null;
  
  for (let line of lines) {
    const trimmed = line.trim();
    
    // Check for empty lines
    if (trimmed === "") {
      if (currentList) {
        blocks.push(currentList);
        currentList = null;
      }
      blocks.push({ type: 'space' });
      continue;
    }
    
    // Check for headers
    const headerMatch = line.match(/^(#{1,4})\s+(.*)/);
    if (headerMatch) {
      if (currentList) {
        blocks.push(currentList);
        currentList = null;
      }
      blocks.push({
        type: 'header',
        level: headerMatch[1].length,
        content: headerMatch[2]
      });
      continue;
    }
    
    // Check for list items
    const listMatch = line.match(/^(\s*)([*+-]|\d+\.)\s+(.*)/);
    if (listMatch) {
      const leadingSpaces = listMatch[1].length;
      const marker = listMatch[2];
      const content = listMatch[3];
      
      let indent = 0;
      if (leadingSpaces >= 6) {
        indent = 2;
      } else if (leadingSpaces >= 3) {
        indent = 1;
      }
      
      const isOrdered = /^\d+\./.test(marker);
      
      const newItem: ListItem = {
        text: content,
        indent: indent,
        isOrdered: isOrdered
      };
      
      if (currentList && currentList.type === 'list') {
        currentList.items?.push(newItem);
      } else {
        if (currentList) {
          blocks.push(currentList);
        }
        currentList = {
          type: 'list',
          items: [newItem]
        };
      }
      continue;
    }
    
    // Default: paragraph
    if (currentList) {
      blocks.push(currentList);
      currentList = null;
    }
    blocks.push({
      type: 'paragraph',
      content: line
    });
  }
  
  if (currentList) {
    blocks.push(currentList);
  }
  
  return blocks;
};

const renderInline = (text: string) => {
  const parts = text.split(/(\*\*.*?\*\*)/g);
  return parts.map((part, index) => {
    if (part.startsWith("**") && part.endsWith("**")) {
      return (
        <strong key={index} className="font-bold text-white">
          {part.slice(2, -2)}
        </strong>
      );
    }
    const codeParts = part.split(/(`.*?`)/g);
    return codeParts.map((subPart, subIndex) => {
      if (subPart.startsWith("`") && subPart.endsWith("`")) {
        return (
          <code key={`${index}-${subIndex}`} className="bg-slate-900 text-pink-400 px-1 py-0.5 rounded font-mono text-[10px] border border-slate-800">
            {subPart.slice(1, -1)}
          </code>
        );
      }
      return subPart;
    });
  });
};

const MarkdownText = ({ text }: { text: string }) => {
  const blocks = parseMarkdown(text);
  
  return (
    <div className="space-y-1.5 font-sans text-xs text-slate-200">
      {blocks.map((block, idx) => {
        switch (block.type) {
          case 'space':
            return <div key={idx} className="h-0.5" />;
          case 'header':
            if (block.level === 1) {
              return <h2 key={idx} className="text-xs font-bold text-white mt-2.5 mb-0.5 uppercase tracking-wider">{renderInline(block.content || "")}</h2>;
            } else if (block.level === 2) {
              return <h3 key={idx} className="text-xs font-semibold text-slate-100 mt-2 mb-0.5">{renderInline(block.content || "")}</h3>;
            } else {
              return <h4 key={idx} className="text-[11px] font-medium text-slate-200 mt-1.5 mb-0.5">{renderInline(block.content || "")}</h4>;
            }
          case 'list':
            return (
              <ul key={idx} className="space-y-1.5 my-1.5 list-none">
                {block.items?.map((item, itemIdx) => {
                  const listStyleType = item.isOrdered 
                    ? "decimal" 
                    : item.indent === 0 
                      ? "disc" 
                      : item.indent === 1 
                        ? "circle" 
                        : "square";
                  
                  const indentClass = item.indent === 0 
                    ? "ml-4" 
                    : item.indent === 1 
                      ? "ml-8 text-slate-300" 
                      : "ml-12 text-slate-400";
                  
                  return (
                    <li 
                      key={itemIdx} 
                      style={{ listStyleType }}
                      className={`list-item ${indentClass} leading-relaxed`}
                    >
                      {renderInline(item.text)}
                    </li>
                  );
                })}
              </ul>
            );
          case 'fallback_notice':
            return (
              <div key={idx} className="bg-amber-500/10 border border-amber-500/25 rounded-xl p-3 mb-3 flex items-start gap-2.5 text-amber-200 font-sans">
                <span className="text-sm select-none mt-0.5">⚠️</span>
                <div className="space-y-0.5">
                  <p className="text-[10px] font-bold text-amber-400 uppercase tracking-wider">General Knowledge Fallback</p>
                  <p className="leading-relaxed text-[11px] text-amber-200/90">{renderInline(block.content || "")}</p>
                </div>
              </div>
            );
          case 'paragraph':
            return <p key={idx} className="leading-relaxed text-slate-200">{renderInline(block.content || "")}</p>;
          default:
            return null;
        }
      })}
    </div>
  );
};

export default function Home() {
  const [sessionId, setSessionId] = useState<string>("");
  const [messages, setMessages] = useState<Message[]>([]);
  const [question, setQuestion] = useState("");
  const [loading, setLoading] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadStatus, setUploadStatus] = useState("");
  const fileRef = useRef<HTMLInputElement>(null);
  const [stats, setStats] = useState<any>(null);
  const [filename, setFilename] = useState<string>("");
  const [restrictToPdf, setRestrictToPdf] = useState<boolean>(true);

  // Progress Bar & Resumable Ingestion State
  const [progressPercent, setProgressPercent] = useState<number>(0);
  const [stageLabel, setStageLabel] = useState<string>("");
  const [timeRemaining, setTimeRemaining] = useState<string | null>(null);
  const [ingestError, setIngestError] = useState<string | null>(null);
  const [isSuccess, setIsSuccess] = useState<boolean>(false);

  // Ingestion context ref for resuming and cancellation
  const activeXhrRef = useRef<XMLHttpRequest | null>(null);
  const isCancelledRef = useRef<boolean>(false);
  const resumeContextRef = useRef<{
    file: File | null;
    sessionId: string;
    filename: string;
    storagePath: string;
    storageType: string;
    totalChunks: number;
    completedChunks: number;
    stage: 'idle' | 'upload' | 'parse' | 'embed' | 'done';
  }>({
    file: null,
    sessionId: "",
    filename: "",
    storagePath: "",
    storageType: "",
    totalChunks: 0,
    completedChunks: 0,
    stage: 'idle'
  });

  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const sid = params.get("session_id");
    if (sid) {
      setSessionId(sid);
      axios
        .get(`${API}/stats/${sid}`)
        .then((res) => {
          setStats(res.data);
          if (res.data.filename) {
            setFilename(res.data.filename);
          }
        })
        .catch((err) => console.error("Failed to load stats for session", err));
    }
  }, []);

  const formatErrorMessage = (err: any): string => {
    const is429 =
      err?.response?.status === 429 ||
      err?.status === 429 ||
      err?.message?.includes("429") ||
      err?.message?.includes("limit reached") ||
      err?.response?.data?.detail?.includes("limit reached") ||
      err?.response?.data?.detail?.includes("Embedding limit reached");

    if (is429) {
      return "Embedding limit reached. Try again in a minute.";
    }

    const detail =
      err?.response?.data?.detail ||
      err?.response?.data?.message ||
      err?.message ||
      "An unexpected error occurred.";

    if (
      detail.toLowerCase().includes("too large") ||
      detail.toLowerCase().includes("200 pages") ||
      detail.toLowerCase().includes("25 mb")
    ) {
      return "PDF too large. Max 200 pages / 25 MB.";
    }

    return detail;
  };

  async function executeUpload(file: File) {
    // 1. Get signed upload URL or fallback local url
    const urlRes = await axios.post(`${API}/upload-url`, {
      filename: file.name,
      file_size: file.size,
    });
    const uploadData = urlRes.data;

    resumeContextRef.current.sessionId = uploadData.session_id;
    resumeContextRef.current.storagePath = uploadData.storage_path;
    resumeContextRef.current.storageType = uploadData.storage_type;
    resumeContextRef.current.filename = uploadData.filename;
    resumeContextRef.current.stage = 'upload';

    // 2. Upload with XMLHttpRequest to monitor upload.onprogress (0-30%)
    await new Promise<void>((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      activeXhrRef.current = xhr;

      xhr.upload.onprogress = (event) => {
        if (event.lengthComputable && event.total > 0) {
          const ratio = event.loaded / event.total;
          const pct = Math.min(30, Math.max(1, Math.round(ratio * 30)));
          setProgressPercent(pct);
          setStageLabel("Uploading PDF...");
        }
      };

      xhr.onload = () => {
        if (xhr.status >= 200 && xhr.status < 300) {
          setProgressPercent(30);
          resolve();
        } else {
          try {
            const errJson = JSON.parse(xhr.responseText);
            reject(new Error(errJson.detail || errJson.message || `Upload failed (${xhr.status})`));
          } catch {
            reject(new Error(xhr.responseText || `Upload failed (${xhr.status})`));
          }
        }
      };

      xhr.onerror = () => reject(new Error("Network error during file upload"));
      xhr.onabort = () => reject(new Error("Upload cancelled"));

      if (uploadData.storage_type === "supabase") {
        xhr.open(uploadData.method || "PUT", uploadData.upload_url, true);
        xhr.setRequestHeader("Content-Type", "application/pdf");
        xhr.send(file);
      } else {
        xhr.open("POST", uploadData.upload_url, true);
        const formData = new FormData();
        formData.append("file", file);
        xhr.send(formData);
      }
    });
  }

  async function executeParseAndChunk() {
    resumeContextRef.current.stage = 'parse';
    setProgressPercent(35);
    setStageLabel("Reading and splitting PDF...");

    const parseRes = await axios.post(`${API}/ingest/parse-and-chunk`, {
      session_id: resumeContextRef.current.sessionId,
      storage_path: resumeContextRef.current.storagePath,
      storage_type: resumeContextRef.current.storageType,
      filename: resumeContextRef.current.filename,
    });

    const parseData = parseRes.data;
    resumeContextRef.current.totalChunks = parseData.total_chunks;
    resumeContextRef.current.completedChunks = parseData.completed_chunks;

    return parseData;
  }

  async function executeEmbeddingLoop() {
    resumeContextRef.current.stage = 'embed';
    const batchTimes: number[] = [];

    while (!isCancelledRef.current) {
      const sid = resumeContextRef.current.sessionId;
      const total = resumeContextRef.current.totalChunks;
      const completed = resumeContextRef.current.completedChunks;

      if (total > 0 && completed >= total) {
        break;
      }

      const currentProgress = total > 0 ? Math.round(40 + (completed / total) * 55) : 40;
      setProgressPercent(Math.min(95, currentProgress));
      setStageLabel(`Embedding chunks ${completed}/${total}...`);

      const batchStart = Date.now();
      const batchRes = await axios.post(`${API}/ingest/embed-batch`, {
        session_id: sid,
        batch_size: 80,
      });

      const batchData = batchRes.data;
      resumeContextRef.current.completedChunks = batchData.completed_chunks;
      resumeContextRef.current.totalChunks = batchData.total_chunks;

      const duration = (Date.now() - batchStart) / 1000;
      batchTimes.push(duration);
      const avgBatchSec = batchTimes.reduce((a, b) => a + b, 0) / batchTimes.length;
      const remainingBatches = Math.ceil(batchData.pending_chunks / 80);
      const estRemainingSec = Math.round(remainingBatches * avgBatchSec);

      if (batchData.pending_chunks > 0) {
        if (estRemainingSec < 5) {
          setTimeRemaining("~5s remaining");
        } else if (estRemainingSec < 60) {
          setTimeRemaining(`~${estRemainingSec}s remaining`);
        } else {
          const mins = Math.floor(estRemainingSec / 60);
          const secs = estRemainingSec % 60;
          setTimeRemaining(`~${mins}m ${secs}s remaining`);
        }
      } else {
        setTimeRemaining(null);
      }

      const updatedProgress = batchData.total_chunks > 0
        ? Math.round(40 + (batchData.completed_chunks / batchData.total_chunks) * 55)
        : 95;
      setProgressPercent(Math.min(95, updatedProgress));
      setStageLabel(`Embedding chunks ${batchData.completed_chunks}/${batchData.total_chunks}...`);

      if (batchData.pending_chunks === 0 || batchData.is_done) {
        break;
      }
    }
  }

  async function executeFinalize() {
    resumeContextRef.current.stage = 'done';
    setProgressPercent(98);
    setStageLabel("Finalizing...");
    setTimeRemaining(null);

    const sid = resumeContextRef.current.sessionId;
    const finalFilename = resumeContextRef.current.filename;
    const totalChunks = resumeContextRef.current.totalChunks;

    try {
      const statsRes = await axios.get(`${API}/stats/${sid}`);
      setStats(statsRes.data);
    } catch (e) {
      console.warn("Could not load stats after ingestion:", e);
    }

    setProgressPercent(100);
    setStageLabel("Done");
    setIsSuccess(true);
    setUploading(false);
    setUploadStatus(`✅ ${finalFilename} ingested — ${totalChunks} chunks`);

    // Smooth transition to document viewer and chat dashboard
    setTimeout(() => {
      setSessionId(sid);
      setFilename(finalFilename);
      const nextUrl = `${window.location.pathname}?session_id=${sid}`;
      window.history.pushState(null, "", nextUrl);
    }, 1000);
  }

  async function startPipeline(file: File) {
    if (!file.name.toLowerCase().endsWith(".pdf")) {
      setIngestError("Only PDF files are supported");
      return;
    }
    if (file.size > 25 * 1024 * 1024) {
      setIngestError("PDF too large. Max 200 pages / 25 MB.");
      return;
    }

    setUploading(true);
    setIngestError(null);
    setIsSuccess(false);
    setProgressPercent(0);
    setStageLabel("Uploading PDF...");
    setTimeRemaining(null);
    isCancelledRef.current = false;

    resumeContextRef.current = {
      file,
      sessionId: "",
      filename: file.name,
      storagePath: "",
      storageType: "",
      totalChunks: 0,
      completedChunks: 0,
      stage: 'upload'
    };

    try {
      // Stage 1: Upload (0-30%)
      await executeUpload(file);
      if (isCancelledRef.current) return;

      // Stage 2: Parse and chunk (30-40%)
      const parseData = await executeParseAndChunk();
      if (isCancelledRef.current) return;

      // If already fully embedded (cached)
      if (parseData.is_done || parseData.pending_chunks === 0) {
        await executeFinalize();
        return;
      }

      // Stage 3: Resumable Embedding Loop (40-95%)
      await executeEmbeddingLoop();
      if (isCancelledRef.current) return;

      // Stage 4: Finalize & Done (95-100%)
      await executeFinalize();
    } catch (err: any) {
      if (isCancelledRef.current) return;
      const friendlyMessage = formatErrorMessage(err);
      console.warn("[Ingestion Warning]", friendlyMessage);
      setUploading(false);
      setIngestError(friendlyMessage);
    }
  }

  async function handleRetry() {
    setIngestError(null);
    setUploading(true);
    isCancelledRef.current = false;
    const ctx = resumeContextRef.current;

    try {
      if (ctx.stage === 'embed' && ctx.sessionId) {
        await executeEmbeddingLoop();
        if (isCancelledRef.current) return;
        await executeFinalize();
      } else if (ctx.stage === 'parse' && ctx.sessionId && ctx.storagePath) {
        const parseData = await executeParseAndChunk();
        if (isCancelledRef.current) return;
        if (parseData.is_done || parseData.pending_chunks === 0) {
          await executeFinalize();
        } else {
          await executeEmbeddingLoop();
          if (isCancelledRef.current) return;
          await executeFinalize();
        }
      } else if (ctx.file) {
        await startPipeline(ctx.file);
      }
    } catch (err: any) {
      if (isCancelledRef.current) return;
      const friendlyMessage = formatErrorMessage(err);
      console.warn("[Retry Ingestion Warning]", friendlyMessage);
      setUploading(false);
      setIngestError(friendlyMessage);
    }
  }

  function handleCancel() {
    isCancelledRef.current = true;
    if (activeXhrRef.current) {
      try {
        activeXhrRef.current.abort();
      } catch {}
      activeXhrRef.current = null;
    }
    setUploading(false);
    setStageLabel("Upload cancelled");
    setTimeRemaining(null);
    setIngestError(null);
  }

  async function handleUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    if (fileRef.current) {
      fileRef.current.value = "";
    }
    await startPipeline(file);
  }

  async function handleAsk() {
    if (!question.trim() || loading) return;
    if (!sessionId) {
      alert("Please upload a PDF first.");
      return;
    }
    const userMsg: Message = { role: "user", content: question };
    setMessages((prev) => [...prev, userMsg]);
    setQuestion("");
    setLoading(true);
    try {
      const history = messages
        .filter((_, i) => i % 2 === 0)
        .map((msg, i) => ({
          question: msg.content,
          answer: messages[i * 2 + 1]?.content || ""
        }));

      const res = await axios.post(`${API}/query`, {
        question,
        session_id: sessionId,
        chat_history: history,
        restrict_to_pdf: restrictToPdf
      });
      const botMsg: Message = {
        role: "assistant",
        content: res.data.answer,
        sources: res.data.sources,
        model: res.data.model,
      };
      setMessages((prev) => [...prev, botMsg]);
    } catch (err: any) {
      const isLimit =
        err?.response?.status === 429 ||
        err?.response?.status === 402 ||
        err?.response?.data?.detail?.includes("limit reached") ||
        err?.message?.includes("limit reached") ||
        err?.message?.includes("429") ||
        err?.message?.includes("402") ||
        err?.message?.includes("credit");
      const errorMessage = isLimit
        ? "Embedding limit reached, try again later."
        : "❌ Something went wrong.";
      setMessages((prev) => [
        ...prev,
        { role: "assistant", content: errorMessage },
      ]);
    } finally {
      setLoading(false);
    }
  }

  if (sessionId) {
    return (
      <main className="h-screen w-screen bg-[#070b13] text-white flex overflow-hidden font-sans">
        {/* Left Side: Document Viewer */}
        <div className="w-1/2 h-full border-r border-slate-800/80 relative bg-slate-950 flex flex-col">
          <div className="px-5 py-3 border-b border-slate-800 bg-[#0f172a]/40 flex items-center justify-between shrink-0 select-none">
            <div className="flex items-center gap-2">
              <span className="w-2 h-2 rounded-full bg-emerald-500" />
              <span className="text-xs font-semibold text-slate-300 truncate max-w-xs">{filename || "Document Viewer"}</span>
            </div>
            <span className="text-[10px] text-slate-500 uppercase font-mono tracking-wider">PDF SOURCE</span>
          </div>
          <div className="flex-1 min-h-0 w-full relative">
            {filename ? (
              <iframe
                src={`${API}/document/${encodeURIComponent(filename)}?session_id=${encodeURIComponent(sessionId)}`}
                className="w-full h-full border-none block overflow-hidden"
                title="Uploaded PDF Document"
              />
            ) : (
              <div className="absolute inset-0 flex flex-col items-center justify-center text-slate-500">
                <div className="relative w-10 h-10 mb-3">
                  <div className="absolute inset-0 rounded-full border-2 border-slate-800 animate-pulse" />
                  <div className="absolute inset-0 rounded-full border-2 border-t-slate-500 animate-spin" />
                </div>
                <div className="text-xs">Loading PDF document...</div>
              </div>
            )}
          </div>
        </div>

        {/* Right Side: RAG Chat & Dashboard Panel */}
        <div className="w-1/2 h-full flex flex-col p-6 md:p-8 space-y-6 bg-[#070b13] overflow-y-auto minimal-scrollbar">
          {/* Header */}
          <div className="flex items-center justify-between border-b border-slate-800 pb-4 shrink-0">
            <div>
              <h1 className="text-xl font-extrabold text-white tracking-tight">
                RAG Document Q&A
              </h1>
              <p className="text-[10px] text-slate-500 mt-1 font-mono">Active Session: {sessionId}</p>
            </div>
            {/* Quick action to upload a new document */}
            <button
              onClick={() => {
                setSessionId("");
                setStats(null);
                setFilename("");
                setMessages([]);
                window.history.pushState(null, "", window.location.pathname);
              }}
              className="text-xs bg-slate-900 hover:bg-slate-850 border border-slate-800 hover:border-slate-700 text-slate-300 hover:text-white px-3 py-1.5 rounded-lg transition-all shadow-lg cursor-pointer"
            >
              Upload New PDF
            </button>
          </div>

          {/* Ingestion status card */}
          <div className="bg-slate-900/40 backdrop-blur border border-slate-800/80 rounded-2xl p-5 shadow-xl shadow-black/20 shrink-0">
            <h2 className="text-xs font-bold text-slate-400 uppercase tracking-wider mb-2.5">Ingestion Status</h2>
            <div className="flex items-center gap-2">
              <span className="relative flex h-2 w-2">
                <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75"></span>
                <span className="relative inline-flex rounded-full h-2 w-2 bg-emerald-500"></span>
              </span>
              <p className="text-xs text-emerald-400/90 font-medium truncate">
                {uploadStatus || `Document chunks indexed and vector store ready.`}
              </p>
            </div>

            <div className="mt-4 grid grid-cols-2 gap-4">
              {/* Mind Map Panel */}
              <Link
                href={`/mindmap/${sessionId}`}
                className="group p-4 bg-gradient-to-br from-indigo-950/20 to-slate-900/60 rounded-xl border border-indigo-500/10 hover:border-indigo-500/30 hover:scale-[1.01] transition-all duration-300 flex flex-col justify-between animate-fade-in"
              >
                <span className="text-xs font-bold text-indigo-300 group-hover:text-indigo-200 transition-colors">Concept Map ➔</span>
                <span className="text-[10px] text-slate-500 mt-1.5 leading-relaxed">Interactive, staggered knowledge graph</span>
              </Link>

              {/* Summary Cards Panel */}
              <Link
                href={`/summary/${sessionId}`}
                className="group p-4 bg-gradient-to-br from-purple-950/20 to-slate-900/60 rounded-xl border border-purple-500/10 hover:border-purple-500/30 hover:scale-[1.01] transition-all duration-300 flex flex-col justify-between animate-fade-in"
              >
                <span className="text-xs font-bold text-purple-300 group-hover:text-purple-200 transition-colors">Summary Cards ➔</span>
                <span className="text-[10px] text-slate-500 mt-1.5 leading-relaxed">Core takeaways & topic card breakdown</span>
              </Link>
            </div>
          </div>

          {/* Metrics */}
          {stats && (
            <div className="bg-slate-900/40 backdrop-blur border border-slate-800/80 rounded-2xl p-5 shadow-xl shadow-black/20 shrink-0">
              <h2 className="text-xs font-bold text-slate-400 uppercase tracking-wider mb-4">Pipeline Metrics</h2>
              <div className="grid grid-cols-2 md:grid-cols-4 gap-3 mb-5">
                <div className="bg-slate-850/40 rounded-xl p-3 border border-slate-800/40 flex flex-col justify-between">
                  <p className="text-[10px] font-medium text-slate-500 uppercase tracking-wider">Indexed Chunks</p>
                  <p className="text-xl font-bold text-blue-400 mt-2 font-mono">{stats.chunks}</p>
                </div>
                <div className="bg-slate-850/40 rounded-xl p-3 border border-slate-800/40 flex flex-col justify-between">
                  <p className="text-[10px] font-medium text-slate-500 uppercase tracking-wider">Retrieval Mode</p>
                  <p className="text-xs font-bold text-emerald-400 mt-2">Hybrid BM25</p>
                </div>
                <div className="bg-slate-850/40 rounded-xl p-3 border border-slate-800/40 flex flex-col justify-between">
                  <p className="text-[10px] font-medium text-slate-500 uppercase tracking-wider">Re-ranking</p>
                  <p className="text-xs font-bold text-purple-400 mt-2">Cross-Encoder</p>
                </div>
                <div className="bg-slate-850/40 rounded-xl p-3 border border-slate-800/40 flex flex-col justify-between">
                  <p className="text-[10px] font-medium text-slate-500 uppercase tracking-wider">Model</p>
                  <p className="text-xs font-bold text-amber-400 mt-2 truncate">Gemini & Gemma</p>
                </div>
              </div>

              <h3 className="text-xs font-bold text-slate-500 uppercase tracking-wider mb-3">RAGAS Evaluation Scores</h3>
              <div className="space-y-3">
                {[
                  { label: "Faithfulness", value: stats.ragas_baseline.faithfulness, gradient: "from-emerald-500 to-teal-400" },
                  { label: "Answer Relevancy", value: stats.ragas_baseline.answer_relevancy, gradient: "from-blue-500 to-indigo-400" },
                  { label: "Context Precision", value: stats.ragas_baseline.context_precision, gradient: "from-purple-500 to-fuchsia-400" },
                ].map(({ label, value, gradient }) => (
                  <div key={label}>
                    <div className="flex justify-between text-[11px] mb-1 font-sans">
                      <span className="text-slate-400 font-medium">{label}</span>
                      <span className="text-slate-200 font-bold">{(value * 100).toFixed(1)}%</span>
                    </div>
                    <div className="w-full bg-slate-950 rounded-full h-2 border border-slate-800/50 overflow-hidden">
                      <div
                        className={`bg-gradient-to-r ${gradient} h-2 rounded-full`}
                        style={{ width: `${value * 100}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Chat Window */}
          <div className="bg-slate-900/40 backdrop-blur border border-slate-800/80 rounded-2xl flex flex-col min-h-[480px] shadow-xl overflow-hidden">
            {/* Header: Integrated Chat (Requirement 4) */}
            <div className="flex items-center justify-between px-5 py-3 border-b border-slate-800/80 bg-slate-900/50 shrink-0 select-none">
              <div className="flex items-center gap-2.5">
                <span className="relative flex h-2 w-2">
                  <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-blue-400 opacity-75"></span>
                  <span className="relative inline-flex rounded-full h-2 w-2 bg-blue-500"></span>
                </span>
                <h3 className="text-xs font-bold text-slate-200 uppercase tracking-widest font-sans">
                  Integrated Chat
                </h3>
              </div>

              {/* RAG Mode Switcher */}
              <div className="flex bg-slate-950/80 rounded-lg p-0.5 border border-slate-800/80 text-[10px]">
                <button
                  type="button"
                  onClick={() => setRestrictToPdf(true)}
                  className={`px-2.5 py-1 rounded-md font-medium cursor-pointer transition-all ${
                    restrictToPdf 
                      ? "bg-blue-600 text-white shadow-sm shadow-blue-600/30" 
                      : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  Strict PDF
                </button>
                <button
                  type="button"
                  onClick={() => setRestrictToPdf(false)}
                  className={`px-2.5 py-1 rounded-md font-medium cursor-pointer transition-all ${
                    !restrictToPdf 
                      ? "bg-blue-600 text-white shadow-sm shadow-blue-600/30" 
                      : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  General Ask
                </button>
              </div>
            </div>

            {/* Message Area */}
            <div className="flex-1 p-5 space-y-4 overflow-y-auto">
              {messages.length === 0 && (
                <div className="h-full flex flex-col items-center justify-center text-center p-4 my-auto select-none">
                  <span className="text-2xl mb-2">💬</span>
                  <p className="text-slate-500 text-xs font-sans">
                    Ask questions about content, statistics, or structure of the uploaded PDF.
                  </p>
                </div>
              )}
              {messages.map((msg, i) => (
                <div key={i} className={`flex ${msg.role === "user" ? "justify-end" : "justify-start"}`}>
                  <div className={`max-w-[85%] rounded-2xl px-4 py-3 text-xs leading-relaxed shadow-lg ${msg.role === "user"
                    ? "bg-gradient-to-br from-blue-600 to-indigo-700 text-white rounded-tr-none"
                    : "bg-slate-800/90 border border-slate-700/50 text-slate-100 rounded-tl-none"
                    }`}>
                    {msg.role === "user" ? (
                      <p className="whitespace-pre-wrap font-sans">{msg.content}</p>
                    ) : (
                      <>
                        {msg.model && msg.model !== "none" && (
                          <div className="flex items-center gap-1.5 mb-2 pb-1.5 border-b border-slate-700/50 text-[10px] select-none">
                            <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse" />
                            <span className="font-semibold text-slate-400 uppercase tracking-wider">Model:</span>
                            <span className="font-mono text-amber-300 bg-slate-900/60 px-1.5 py-0.5 rounded border border-slate-700/70">
                              {msg.model}
                            </span>
                          </div>
                        )}
                        <MarkdownText text={msg.content} />
                      </>
                    )}
                    {msg.sources && msg.sources.length > 0 && (
                      <div className="mt-2.5 pt-2 border-t border-slate-700/50">
                        <p className="text-[10px] font-bold text-slate-400 uppercase tracking-wider mb-1">Sources</p>
                        <div className="flex flex-wrap gap-1">
                          {[...new Set(msg.sources.map((s) => s.page))].map((page) => (
                            <span key={page} className="text-[10px] bg-slate-750/80 border border-slate-700 text-slate-300 rounded px-2 py-0.5 font-mono">
                              Pg. {page}
                            </span>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                </div>
              ))}
              {loading && (
                <div className="flex justify-start">
                  <div className="bg-slate-800/90 border border-slate-700/50 rounded-2xl rounded-tl-none px-4 py-3 text-xs text-slate-400 flex items-center gap-1.5 shadow-lg select-none">
                    <span className="w-1.5 h-1.5 rounded-full bg-slate-400 animate-bounce" style={{ animationDelay: "0ms" }} />
                    <span className="w-1.5 h-1.5 rounded-full bg-slate-400 animate-bounce" style={{ animationDelay: "150ms" }} />
                    <span className="w-1.5 h-1.5 rounded-full bg-slate-400 animate-bounce" style={{ animationDelay: "300ms" }} />
                  </div>
                </div>
              )}
            </div>

            {/* Input */}
            <div className="p-4 border-t border-slate-800/80 bg-slate-900/20 flex gap-3">
              <input
                className="flex-1 bg-slate-850 border border-slate-850 rounded-xl px-4 py-2.5 text-xs outline-none focus:ring-1 focus:ring-blue-500 focus:border-blue-500 text-white placeholder-slate-500 font-sans"
                placeholder="Ask a question..."
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                onKeyDown={(e) => e.key === "Enter" && handleAsk()}
              />
              <button
                onClick={handleAsk}
                disabled={loading}
                className="bg-blue-600 hover:bg-blue-500 disabled:opacity-50 text-white px-4 py-2.5 rounded-xl text-xs font-bold transition-all shadow-md shadow-blue-600/30"
              >
                Ask
              </button>
            </div>
          </div>
        </div>
      </main>
    );
  }

  return (
    <main className="min-h-screen w-full bg-[#070b13] text-white flex flex-col items-center justify-center p-6 md:p-12 font-sans relative overflow-y-auto minimal-scrollbar">
      {/* Background ambient glows */}
      <div className="absolute top-1/4 left-1/4 -translate-x-1/2 -translate-y-1/2 w-96 h-96 rounded-full bg-blue-500/10 blur-[100px] pointer-events-none" />
      <div className="absolute bottom-1/4 right-1/4 translate-x-1/2 translate-y-1/2 w-96 h-96 rounded-full bg-purple-500/10 blur-[100px] pointer-events-none" />

      <div className="w-full max-w-3xl flex flex-col items-center text-center z-10">
        <h1 className="text-4xl md:text-5xl font-extrabold tracking-tight text-white">
          RAG Document Q&A
        </h1>
        <p className="text-slate-400 text-sm md:text-base mt-3 max-w-md leading-relaxed font-sans">
          Upload any PDF report, manuscript, or textbook. Instant retrieval, structured concept mindmaps, and topic summary cards await you.
        </p>

        {/* Upload Dropzone */}
        <div className="w-full max-w-xl bg-slate-900/40 backdrop-blur border border-slate-800/80 rounded-2xl p-6 sm:p-8 mt-10 shadow-2xl shadow-black/45">
          <h2 className="text-md font-bold text-white mb-4 font-sans">Upload PDF Document</h2>

          <div
            className={`border-2 border-dashed rounded-xl p-6 sm:p-8 text-center transition-all duration-300 ${
              uploading
                ? "border-slate-800/50 bg-slate-950/40 cursor-not-allowed opacity-60"
                : "border-slate-800 hover:border-blue-500/50 bg-slate-950/20 hover:bg-slate-900/20 cursor-pointer group"
            }`}
            onClick={() => {
              if (!uploading) fileRef.current?.click();
            }}
          >
            <div className={`text-3xl mb-3 ${!uploading ? "group-hover:scale-110" : ""} transition-transform duration-200`}>
              📂
            </div>
            <p className="text-sm font-semibold text-slate-300">
              {uploading ? "Ingestion in progress..." : "Click to select PDF file"}
            </p>
            <p className="text-xs text-slate-500 mt-1 font-sans">
              Max 200 pages / 25 MB. Document chunks will be parsed instantly.
            </p>
            <input
              ref={fileRef}
              type="file"
              accept=".pdf"
              disabled={uploading}
              className="hidden"
              onChange={handleUpload}
            />
          </div>

          {/* Progress Bar & Ingestion Status Section */}
          {(uploading || ingestError || stageLabel) && (
            <div className="mt-6 space-y-3 bg-slate-950/50 border border-slate-800/70 rounded-xl p-4">
              {/* Status Header: Label on Left, ETA & Percentage on Right */}
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-1 text-xs">
                <div className="flex items-center gap-2 font-medium">
                  {uploading && !ingestError && (
                    <span className="w-2 h-2 rounded-full bg-blue-400 animate-ping" />
                  )}
                  {ingestError && <span className="text-rose-400 text-sm">⚠️</span>}
                  {isSuccess && <span className="text-emerald-400 text-sm">✅</span>}
                  <span
                    className={
                      ingestError
                        ? "text-rose-300 font-semibold"
                        : isSuccess
                        ? "text-emerald-300 font-semibold"
                        : "text-slate-200"
                    }
                  >
                    {stageLabel || "Processing..."}
                  </span>
                </div>
                <div className="flex items-center gap-2 text-slate-400 font-mono text-[11px] self-end sm:self-auto">
                  {timeRemaining && !ingestError && !isSuccess && (
                    <span className="text-amber-400/90 font-sans">{timeRemaining}</span>
                  )}
                  <span className="font-bold text-slate-200">{progressPercent}%</span>
                </div>
              </div>

              {/* Progress Bar Container */}
              <div
                role="progressbar"
                aria-valuenow={progressPercent}
                aria-valuemin={0}
                aria-valuemax={100}
                aria-label="Document ingestion progress"
                className="w-full bg-slate-800/80 rounded-full h-2.5 overflow-hidden border border-slate-700/60 p-0.5"
              >
                <div
                  className={`h-full rounded-full transition-all duration-300 ${
                    ingestError
                      ? "bg-rose-500 shadow-md shadow-rose-500/50"
                      : isSuccess
                      ? "bg-emerald-500 shadow-md shadow-emerald-500/50"
                      : "bg-gradient-to-r from-blue-500 via-indigo-500 to-cyan-400 shadow-md shadow-blue-500/30"
                  }`}
                  style={{ width: `${Math.min(100, Math.max(0, progressPercent))}%` }}
                />
              </div>

              {/* Error Message & Retry / Action Buttons */}
              {ingestError && (
                <div className="pt-2 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3 border-t border-rose-500/20">
                  <p className="text-xs text-rose-400 font-medium leading-relaxed">
                    {ingestError}
                  </p>
                  <div className="flex items-center gap-2 shrink-0 w-full sm:w-auto">
                    <button
                      type="button"
                      onClick={handleRetry}
                      className="flex-1 sm:flex-none text-xs bg-rose-600 hover:bg-rose-500 text-white font-semibold px-3 py-1.5 rounded-lg transition-all shadow-md shadow-rose-600/30 cursor-pointer"
                    >
                      Retry
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setIngestError(null);
                        setProgressPercent(0);
                        setStageLabel("");
                        setTimeRemaining(null);
                      }}
                      className="text-xs bg-slate-800 hover:bg-slate-700 text-slate-300 px-3 py-1.5 rounded-lg transition-all cursor-pointer"
                    >
                      Dismiss
                    </button>
                  </div>
                </div>
              )}

              {/* Cancel Button during active ingestion */}
              {uploading && !ingestError && (
                <div className="pt-2 flex justify-end border-t border-slate-800/50">
                  <button
                    type="button"
                    onClick={handleCancel}
                    className="text-xs text-slate-400 hover:text-rose-400 hover:bg-rose-500/10 border border-slate-700/60 hover:border-rose-500/30 px-3 py-1 rounded-lg transition-all cursor-pointer"
                  >
                    Cancel
                  </button>
                </div>
              )}

              {/* Success Done State */}
              {isSuccess && (
                <div className="pt-1 flex items-center justify-between">
                  <span className="text-[11px] text-emerald-400 font-sans">
                    Document processed successfully. Launching workspace...
                  </span>
                  <button
                    type="button"
                    onClick={() => {
                      if (resumeContextRef.current.sessionId) {
                        setSessionId(resumeContextRef.current.sessionId);
                        setFilename(resumeContextRef.current.filename);
                      }
                    }}
                    className="text-xs bg-emerald-600 hover:bg-emerald-500 text-white font-semibold px-3 py-1 rounded-lg transition-all cursor-pointer"
                  >
                    Open Now ➔
                  </button>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Feature Cards Grid (Static Highlights) */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-6 w-full mt-16 max-w-4xl text-left">
          <div className="p-5 bg-slate-900/20 border border-slate-800/50 rounded-2xl">
            <span className="text-xl">📊</span>
            <h3 className="text-sm font-bold text-slate-200 mt-2 font-sans">Deep Ingestion</h3>
            <p className="text-xs text-slate-500 mt-1 font-sans leading-relaxed">
              Splits PDFs into clean semantic chunks with metadata, calculating baseline RAGAS scores automatically.
            </p>
          </div>
          <div className="p-5 bg-slate-900/20 border border-slate-800/50 rounded-2xl">
            <span className="text-xl">🧬</span>
            <h3 className="text-sm font-bold text-slate-200 mt-2 font-sans">Interactive Concept Map</h3>
            <p className="text-xs text-slate-500 mt-1 font-sans leading-relaxed">
              Generates static, staggered D3 knowledge graphs mapping core topics and concepts without overlap.
            </p>
          </div>
          <div className="p-5 bg-slate-900/20 border border-slate-800/50 rounded-2xl">
            <span className="text-xl">🎴</span>
            <h3 className="text-sm font-bold text-slate-200 mt-2 font-sans">Topic Summary Cards</h3>
            <p className="text-xs text-slate-500 mt-1 font-sans leading-relaxed">
              Structures complex documents into summary theme cards containing key bullet takeaways and source page numbers.
            </p>
          </div>
        </div>
      </div>
    </main>
  );
}