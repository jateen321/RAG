'use client';

import { ChangeEvent, ClipboardEvent, FormEvent, KeyboardEvent, type CSSProperties, useCallback, useEffect, useRef, useState } from 'react';

import { AnswerMarkdown } from './answer-markdown';
import { AuthSession, useAuth } from './auth-gate';

const API_URL = process.env.NEXT_PUBLIC_RAG_API_URL || 'http://localhost:8000';
// Side panels default to a share of the window so the answer keeps ~63% of it:
// library 15% + sources 22%. A width the user drags is kept instead.
const LIBRARY_WIDTH_RATIO = 0.15;
const EVIDENCE_WIDTH_RATIO = 0.22;
const DEFAULT_EVIDENCE_WIDTH = 280;
const MIN_EVIDENCE_WIDTH = 240;
const MAX_EVIDENCE_WIDTH = 520;
const EVIDENCE_WIDTH_STEP = 16;
const DEFAULT_LIBRARY_WIDTH = 200;
const MIN_LIBRARY_WIDTH = 180;
const MAX_LIBRARY_WIDTH = 480;
const DEFAULT_HISTORY_HEIGHT = 230;
const MIN_HISTORY_HEIGHT = 96;
const MAX_HISTORY_HEIGHT = 420;
const RESIZE_STEP = 16;

type ResizePointerEvent = {
  button: number;
  clientX: number;
  clientY: number;
  currentTarget: HTMLDivElement;
  pointerId: number;
};

function ratioWidth(viewportWidth: number, ratio: number, min: number, max: number) {
  return Math.round(Math.min(max, Math.max(min, viewportWidth * ratio)));
}

function evidenceWidthLimit(viewportWidth: number, libraryCollapsed: boolean, libraryWidth: number) {
  const availableWidth = viewportWidth - (libraryCollapsed ? 0 : libraryWidth) - 480;
  return Math.min(Math.max(MIN_EVIDENCE_WIDTH, availableWidth), MAX_EVIDENCE_WIDTH);
}

function clampEvidenceWidth(width: number, viewportWidth: number, libraryCollapsed: boolean, libraryWidth: number) {
  return Math.min(evidenceWidthLimit(viewportWidth, libraryCollapsed, libraryWidth), Math.max(MIN_EVIDENCE_WIDTH, width));
}

function libraryWidthLimit(viewportWidth: number, contextCollapsed: boolean, contextWidth: number) {
  const availableWidth = viewportWidth - (contextCollapsed ? 48 : contextWidth) - 480;
  return Math.min(Math.max(MIN_LIBRARY_WIDTH, availableWidth), MAX_LIBRARY_WIDTH);
}

function clampLibraryWidth(width: number, viewportWidth: number, contextCollapsed: boolean, contextWidth: number) {
  return Math.min(libraryWidthLimit(viewportWidth, contextCollapsed, contextWidth), Math.max(MIN_LIBRARY_WIDTH, width));
}

function historyHeightLimit(viewportHeight: number) {
  return Math.min(Math.max(MIN_HISTORY_HEIGHT, viewportHeight - 360), MAX_HISTORY_HEIGHT);
}

type DocumentInfo = {
  source: string;
  chunks: number;
  pages?: number;
  source_type?: string;
  source_url?: string;
  // Set by the API: true when DELETE /documents/{source} would accept it from
  // this caller (an admin's shared library, or the user's own uploads).
  deletable?: boolean;
};

type HealthResponse = {
  status: string;
  total_chunks?: number;
  documents?: DocumentInfo[];
};

type Source = {
  chunk_id?: string;
  page?: number;
  source: string;
  citation_label?: string;
  distance?: number | null;
  preview: string;
  source_type?: string;
  timestamp?: string;
  timestamp_url?: string;
  source_url?: string;
  video_title?: string;
};

type Passage = {
  chunk_id: string;
  source: string;
  text: string;
  page_number?: number;
  chunk_index?: number;
  source_type?: string;
  start_seconds?: number;
  end_seconds?: number;
};

type PassageViewer = {
  source: Source;
  passage?: Passage;
  loading: boolean;
  error?: string;
};

type RetrievalDiagnostics = {
  route?: 'direct' | 'expanded';
  score?: number;
  top_distance?: number | null;
  margin?: number | null;
  source_concentration?: number;
};

// Per-step latencies in seconds, as the API reports them (keys ending in _s).
type Timings = Partial<Record<string, number>>;

type AskResponse = {
  answer: string;
  sources?: Source[];
  timings?: Timings;
  conversation_id?: string | null;
  exchange_id?: string;
  answer_basis?: 'documents' | 'web';
  generated_image_id?: string;
  retrieval?: {
    route?: 'direct' | 'expanded';
    confidence?: RetrievalDiagnostics;
  };
};

type Conversation = {
  id: string;
  question: string;
  answer?: string;
  sources?: Source[];
  totalSeconds?: number;
  timings?: Timings;
  pending?: boolean;
  error?: string;
  answerBasis?: 'documents' | 'web';
  generatedImageUrl?: string;
  requestedWeb?: boolean;
  requestedImage?: boolean;
  retrieval?: AskResponse['retrieval'];
};

type ConversationSummary = {
  id: string;
  title: string;
  exchange_count: number;
  created_at: string;
  updated_at: string;
};

type ConversationDetail = ConversationSummary & {
  exchanges: Array<{
    id: string;
    question: string;
    answer: string;
    sources: Source[];
    total_seconds?: number;
    answer_basis?: 'documents' | 'web';
    generated_image_id?: string;
  }>;
};

type Notice = { tone: 'success' | 'error'; text: string } | null;

type PendingUpload = {
  files: File[];
  folderName?: string;
  skippedUnsupported: number;
  skippedOversize: number;
};

// Lives outside the dialog so progress keeps showing in the header after the dialog is closed.
type UploadJob = {
  selection: PendingUpload; // kept so clicking the header pill can reopen the dialog
  total: number;
  done: number;
  current: string;
  waiting: boolean;
};

type PromptImage = {
  file: File;
  previewUrl: string;
};

const PROMPT_IMAGE_TYPES = ['image/jpeg', 'image/png', 'image/webp'];
const MAX_PROMPT_IMAGE_BYTES = 10 * 1024 * 1024;
const generatedImageUrl = (imageId: string) => `${API_URL}/generated-images/${encodeURIComponent(imageId)}`;

const suggestions = [
  'नचिकेता ने मृत्यु के बाद क्या होता है, यह यम से पूछा। यम ने जवाब टालने के लिए उसे कौन-कौन से आकर्षक वरदान देने चाहे?',
  'How did Chandarava fool the forest animals into making him king, and what finally exposed him?',
  'कौटिल्य के अर्थशास्त्र में राजा के spies का काम सिर्फ अपराध पकड़ना नहीं था—वे प्रजा की कौन-सी समस्याएँ पता लगाते थे?',
  'कलिंग युद्ध के बाद अशोक ने “विजय” का अर्थ कैसे बदला?',
  'The Gita says to act without attachment to results. What does it add to guard against using that teaching as an excuse for inaction?',
];

class RequestError extends Error {
  status: number;
  reason: string | null;

  constructor(message: string, status: number, reason: string | null) {
    super(message);
    this.status = status;
    this.reason = reason;
  }
}

const BUSY_RETRY_DELAYS_MS = [5000, 10000];
const BUSY_RETRY_INTERVAL_MS = 15000;
const BUSY_WAIT_BUDGET_MS = 10 * 60 * 1000;

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_URL}${path}`, { ...init, credentials: 'include' });
  } catch {
    throw new Error('We can’t connect to the library right now. Please try again.');
  }

  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    let message = payload !== null && typeof payload === 'object' && 'detail' in payload && typeof payload.detail === 'string'
      ? payload.detail
      : `Request failed (${response.status}).`;
    const retryAfter = Number(response.headers.get('Retry-After'));
    if (response.status === 429 && Number.isFinite(retryAfter) && retryAfter > 0) {
      message = `${message} Try again in ${Math.ceil(retryAfter)} seconds.`;
    }
    throw new RequestError(message, response.status, response.headers.get('X-RateLimit-Reason'));
  }
  return payload as T;
}

// Leaf steps in the order they run. Aggregates (retrieval_s, vector_retrieval_s,
// total_s) are left out so no time is counted twice.
const LATENCY_STEPS: Array<[key: string, label: string]> = [
  ['history_s', 'Load chat history'],
  ['contextualize_s', 'Follow-up check (LLM rewrite if needed)'],
  ['direct_probe_s', 'Direct probe (embed + search)'],
  ['query_planning_s', 'Plan queries (LLM)'],
  ['embedding_s', 'Embed query (Gemini)'],
  ['vector_search_s', 'Vector search (Chroma)'],
  ['reranking_s', 'Fuse + rerank (LLM)'],
  ['generation_s', 'Generate answer (LLM)'],
  ['image_generation_s', 'Generate image'],
  ['save_s', 'Save to history'],
];

function formatLatency(seconds: number) {
  return seconds < 1 ? `${Math.round(seconds * 1000)} ms` : `${seconds.toFixed(2)} s`;
}

function LatencyBreakdown({ timings, route, web }: { timings: Timings; route?: string; web: boolean }) {
  const total = timings.request_total_s ?? timings.total_s;
  if (total == null) return null;
  const rows = LATENCY_STEPS
    .filter(([key]) => (timings[key] ?? 0) > 0)
    .map(([key, label]) => [key === 'generation_s' && web ? 'Web search + answer (LLM)' : label, timings[key] as number] as const);
  const other = total - rows.reduce((sum, [, seconds]) => sum + seconds, 0);
  if (other >= 0.001) rows.push(['Other (untimed)', other]);
  return (
    <details className="latency-breakdown">
      <summary>Latency breakdown · {formatLatency(total)}{route ? ` · ${route} route` : ''}</summary>
      <table>
        <tbody>
          {rows.map(([label, seconds]) => (
            <tr key={label}>
              <th scope="row">{label}</th>
              <td>{formatLatency(seconds)}</td>
              <td>{Math.round((seconds / total) * 100)}%</td>
            </tr>
          ))}
        </tbody>
      </table>
    </details>
  );
}

function BookIcon({ youtube = false }: { youtube?: boolean }) {
  if (youtube) return <span className="video-icon" aria-hidden="true">▶</span>;
  return <span className="book-icon" aria-hidden="true"><span /><span /></span>;
}

function locationLabel(source: Source) {
  if (source.source_type === 'web') return 'Web source';
  if (source.source_type === 'youtube') return source.timestamp ? `Timestamp ${source.timestamp}` : 'Video transcript';
  if (source.source_type === 'text' || source.source_type === 'markdown') return source.page ? `Document section ${source.page}` : 'Document passage';
  return source.page ? `Page ${source.page}` : 'PDF passage';
}

// Guests may open shared sources too; the API decides which documents a
// request can read, so the client never hides a link based on sign-in state.
function sourceHref(source: Source) {
  if (source.timestamp_url) return source.timestamp_url;
  if (source.source_url) return source.source_url;
  if (!['pdf', 'text', 'markdown'].includes(source.source_type || '')) return null;
  const encodedPath = source.source.split('/').map(encodeURIComponent).join('/');
  const pageAnchor = source.source_type === 'pdf' && source.page ? `#page=${source.page}` : '';
  return `${API_URL}/documents/${encodedPath}${pageAnchor}`;
}

function documentHref(document: DocumentInfo) {
  if (document.source_type === 'youtube') return document.source_url || null;
  if (!['pdf', 'text', 'markdown'].includes(document.source_type || '')) return null;
  const encodedPath = document.source.split('/').map(encodeURIComponent).join('/');
  return `${API_URL}/documents/${encodedPath}`;
}

function LoadingAnswer({ web = false }: { web?: boolean }) {
  return (
    <div className="thinking" role="status">
      <span /><span /><span />
      <p>{web ? 'Searching the web and checking sources…' : 'Searching your library and composing a grounded answer…'}</p>
    </div>
  );
}

export default function ChatWorkspace() {
  const { identity, checking: checkingAuth } = useAuth();
  const isAuthenticated = Boolean(identity);
  const isAdmin = identity?.is_admin === true;
  // Signed-in users read the shared library plus their own uploads; admins
  // curate the shared library; guests read the shared library.
  const libraryLabel = isAuthenticated && !isAdmin ? 'Your library' : 'Shared library';
  const libraryPhrase = isAuthenticated && !isAdmin ? 'your library' : 'the shared library';
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState('');
  const [question, setQuestion] = useState('');
  const [promptImage, setPromptImage] = useState<PromptImage | null>(null);
  const [useWebMode, setUseWebMode] = useState(false);
  const [generateImageMode, setGenerateImageMode] = useState(false);
  const [editingMessageId, setEditingMessageId] = useState<string | null>(null);
  const [editedQuestion, setEditedQuestion] = useState('');
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [conversationHistory, setConversationHistory] = useState<ConversationSummary[]>([]);
  const [activeConversationId, setActiveConversationId] = useState<string | null>(null);
  const [loadingConversation, setLoadingConversation] = useState(false);
  const [deletingSource, setDeletingSource] = useState<string | null>(null);
  const [activeSources, setActiveSources] = useState<Source[]>([]);
  const [passageViewer, setPassageViewer] = useState<PassageViewer | null>(null);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [contextCollapsed, setContextCollapsed] = useState(false);
  const [contextWidth, setContextWidth] = useState(DEFAULT_EVIDENCE_WIDTH);
  const [contextMaxWidth, setContextMaxWidth] = useState(MAX_EVIDENCE_WIDTH);
  const [contextResizing, setContextResizing] = useState(false);
  const [libraryWidth, setLibraryWidth] = useState(DEFAULT_LIBRARY_WIDTH);
  const libraryResizedByUser = useRef(false);
  const evidenceResizedByUser = useRef(false);
  const [libraryMaxWidth, setLibraryMaxWidth] = useState(MAX_LIBRARY_WIDTH);
  const [libraryResizing, setLibraryResizing] = useState(false);
  const [historyHeight, setHistoryHeight] = useState(DEFAULT_HISTORY_HEIGHT);
  const [historyMaxHeight, setHistoryMaxHeight] = useState(MAX_HISTORY_HEIGHT);
  const [historyResizing, setHistoryResizing] = useState(false);
  const [mobileLibraryOpen, setMobileLibraryOpen] = useState(false);
  const [pendingUpload, setPendingUpload] = useState<PendingUpload | null>(null);
  const [uploadJob, setUploadJob] = useState<UploadJob | null>(null);
  const [youtubeOpen, setYoutubeOpen] = useState(false);
  const [youtubeUrl, setYoutubeUrl] = useState('');
  const [busyAction, setBusyAction] = useState<'upload' | 'youtube' | null>(null);
  const [notice, setNotice] = useState<Notice>(null);
  const fileInput = useRef<HTMLInputElement>(null);
  const folderInput = useRef<HTMLInputElement>(null);
  const threadEnd = useRef<HTMLDivElement>(null);
  const editInput = useRef<HTMLTextAreaElement>(null);
  const promptImageInput = useRef<HTMLInputElement>(null);

  const refreshHealth = useCallback(async () => {
    try {
      const data = await requestJson<HealthResponse>('/health');
      setHealth(data);
      setHealthError('');
    } catch (error) {
      setHealthError(error instanceof Error ? error.message : 'Could not load the library.');
    }
  }, []);

  const loadConversation = useCallback(async (conversationId: string) => {
    setLoadingConversation(true);
    try {
      const detail = await requestJson<ConversationDetail>(`/conversations/${conversationId}`);
      setEditingMessageId(null);
      setEditedQuestion('');
      setActiveConversationId(detail.id);
      setConversations(detail.exchanges.map((exchange) => ({
        id: exchange.id,
        question: exchange.question,
        answer: exchange.answer,
        sources: exchange.sources,
        totalSeconds: exchange.total_seconds,
        answerBasis: exchange.answer_basis,
        generatedImageUrl: exchange.generated_image_id ? generatedImageUrl(exchange.generated_image_id) : undefined,
        requestedWeb: exchange.answer_basis === 'web',
        requestedImage: Boolean(exchange.generated_image_id),
      })));
      setActiveSources(detail.exchanges.at(-1)?.sources || []);
      setMobileLibraryOpen(false);
    } catch (error) {
      setNotice({ tone: 'error', text: error instanceof Error ? error.message : 'Could not load that conversation.' });
    } finally {
      setLoadingConversation(false);
    }
  }, []);

  const refreshConversationHistory = useCallback(async (openMostRecent = false) => {
    try {
      const data = await requestJson<{ conversations: ConversationSummary[] }>('/conversations');
      setConversationHistory(data.conversations);
      if (openMostRecent && data.conversations[0]) {
        await loadConversation(data.conversations[0].id);
      }
    } catch (error) {
      setNotice({ tone: 'error', text: error instanceof Error ? error.message : 'Could not load conversation history.' });
    }
  }, [loadConversation]);

  useEffect(() => {
    if (!checkingAuth) void refreshHealth();
  }, [checkingAuth, identity?.uid, identity?.is_admin, refreshHealth]);
  const previousUid = useRef<string | null>(null);
  useEffect(() => {
    if (checkingAuth) return;
    const signedOut = previousUid.current !== null && !identity;
    previousUid.current = identity?.uid ?? null;
    if (signedOut) {
      // Signing out ends access on the server, but whatever the page already
      // loaded would otherwise stay on screen: the open chat, its citations,
      // and any passage from a private upload. Clear it so the next person at
      // this computer starts from an empty guest session.
      setConversations([]);
      setActiveSources([]);
      setPassageViewer(null);
      setEditingMessageId(null);
      setEditedQuestion('');
      setQuestion('');
    }
    if (identity) {
      void refreshConversationHistory(true);
    } else {
      setConversationHistory([]);
      setActiveConversationId(null);
      setUseWebMode(false);
      setGenerateImageMode(false);
      setPromptImage((current) => {
        if (current) URL.revokeObjectURL(current.previewUrl);
        return null;
      });
      setPendingUpload(null);
      setYoutubeOpen(false);
    }
  }, [checkingAuth, identity, refreshConversationHistory]);
  useEffect(() => { threadEnd.current?.scrollIntoView({ behavior: 'smooth' }); }, [conversations]);
  useEffect(() => { editInput.current?.focus(); }, [editingMessageId]);
  useEffect(() => {
    const fitEvidencePanel = () => {
      setContextMaxWidth(evidenceWidthLimit(window.innerWidth, sidebarCollapsed, libraryWidth));
      setContextWidth((width) => clampEvidenceWidth(
        evidenceResizedByUser.current
          ? width
          : ratioWidth(window.innerWidth, EVIDENCE_WIDTH_RATIO, MIN_EVIDENCE_WIDTH, MAX_EVIDENCE_WIDTH),
        window.innerWidth, sidebarCollapsed, libraryWidth,
      ));
    };
    fitEvidencePanel();
    window.addEventListener('resize', fitEvidencePanel);
    return () => window.removeEventListener('resize', fitEvidencePanel);
  }, [libraryWidth, sidebarCollapsed]);
  useEffect(() => {
    const fitLibraryPanel = () => {
      setLibraryMaxWidth(libraryWidthLimit(window.innerWidth, contextCollapsed, contextWidth));
      setLibraryWidth((width) => clampLibraryWidth(
        libraryResizedByUser.current
          ? width
          : ratioWidth(window.innerWidth, LIBRARY_WIDTH_RATIO, MIN_LIBRARY_WIDTH, MAX_LIBRARY_WIDTH),
        window.innerWidth, contextCollapsed, contextWidth,
      ));
    };
    fitLibraryPanel();
    window.addEventListener('resize', fitLibraryPanel);
    return () => window.removeEventListener('resize', fitLibraryPanel);
  }, [contextCollapsed, contextWidth]);
  useEffect(() => {
    const fitHistory = () => {
      setHistoryMaxHeight(historyHeightLimit(window.innerHeight));
      setHistoryHeight((height) => Math.min(historyHeightLimit(window.innerHeight), Math.max(MIN_HISTORY_HEIGHT, height)));
    };
    fitHistory();
    window.addEventListener('resize', fitHistory);
    return () => window.removeEventListener('resize', fitHistory);
  }, []);
  useEffect(() => {
    if (!notice) return;
    const timer = window.setTimeout(() => setNotice(null), 5000);
    return () => window.clearTimeout(timer);
  }, [notice]);
  function clearPromptImage() {
    setPromptImage((current) => {
      if (current) URL.revokeObjectURL(current.previewUrl);
      return null;
    });
    if (promptImageInput.current) promptImageInput.current.value = '';
  }

  function attachPromptImage(file: File) {
    if (!PROMPT_IMAGE_TYPES.includes(file.type)) {
      setNotice({ tone: 'error', text: 'Choose a PNG, JPEG, or WebP image.' });
      return;
    }
    if (!file.size) {
      setNotice({ tone: 'error', text: 'The selected image is empty.' });
      return;
    }
    if (file.size > MAX_PROMPT_IMAGE_BYTES) {
      setNotice({ tone: 'error', text: 'Choose an image no larger than 10 MB.' });
      return;
    }
    setPromptImage((current) => {
      if (current) URL.revokeObjectURL(current.previewUrl);
      return { file, previewUrl: URL.createObjectURL(file) };
    });
  }

  function choosePromptImage(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (file) attachPromptImage(file);
    event.target.value = '';
  }

  function pastePromptImage(event: ClipboardEvent<HTMLTextAreaElement>) {
    const file = Array.from(event.clipboardData.items)
      .find((item) => item.kind === 'file' && item.type.startsWith('image/'))
      ?.getAsFile();
    if (!file) return;
    event.preventDefault();
    attachPromptImage(file);
  }

  async function ask(
    nextQuestion = question,
    nextImage = promptImage?.file,
    modes = { useWeb: useWebMode, generateImage: generateImageMode },
  ) {
    const cleanQuestion = nextQuestion.trim();
    if (!cleanQuestion || conversations.some((message) => message.pending)) return;

    const id = crypto.randomUUID();
    setQuestion('');
    setUseWebMode(false);
    setGenerateImageMode(false);
    if (nextImage) clearPromptImage();
    setConversations((current) => [...current, {
      id,
      question: cleanQuestion,
      pending: true,
      answerBasis: modes.useWeb ? 'web' : 'documents',
      requestedWeb: modes.useWeb,
      requestedImage: modes.generateImage,
    }]);
    try {
      let path = '/ask';
      let request: RequestInit;
      if (nextImage) {
        const body = new FormData();
        body.append('question', cleanQuestion);
        body.append('image', nextImage);
        body.append('use_web', String(modes.useWeb));
        body.append('generate_image', String(modes.generateImage));
        if (isAuthenticated && activeConversationId) body.append('conversation_id', activeConversationId);
        path = '/ask/image';
        request = { method: 'POST', body };
      } else {
        request = {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            question: cleanQuestion,
            conversation_id: isAuthenticated ? activeConversationId || undefined : undefined,
            use_web: isAuthenticated && modes.useWeb,
            generate_image: isAuthenticated && modes.generateImage,
          }),
        };
      }
      const data = await requestJson<AskResponse>(path, request);
      setConversations((current) => current.map((message) => message.id === id ? {
        ...message,
        id: data.exchange_id || id,
        pending: false,
        answer: data.answer,
        sources: data.sources ?? [],
        totalSeconds: data.timings?.total_s,
        timings: data.timings,
        answerBasis: data.answer_basis,
        retrieval: data.retrieval,
        generatedImageUrl: data.generated_image_id ? generatedImageUrl(data.generated_image_id) : undefined,
      } : message));
      if (data.conversation_id) setActiveConversationId(data.conversation_id);
      setActiveSources(data.sources ?? []);
      if (isAuthenticated) await refreshConversationHistory();
    } catch (error) {
      setConversations((current) => current.map((message) => message.id === id ? {
        ...message,
        pending: false,
        error: error instanceof Error ? error.message : 'The question could not be answered.',
      } : message));
    }
  }

  function beginEditing(message: Conversation) {
    setEditingMessageId(message.id);
    setEditedQuestion(message.question);
  }

  function cancelEditing() {
    setEditingMessageId(null);
    setEditedQuestion('');
  }

  async function saveEditedQuestion(message: Conversation) {
    const cleanQuestion = editedQuestion.trim();
    if (!activeConversationId || !cleanQuestion || isAsking) return;
    const previousMessages = conversations;
    const messageIndex = previousMessages.findIndex((item) => item.id === message.id);
    if (messageIndex === -1) return;

    cancelEditing();
    setConversations(previousMessages.slice(0, messageIndex + 1).map((item) => item.id === message.id ? {
      ...item,
      question: cleanQuestion,
      answer: undefined,
      sources: undefined,
      totalSeconds: undefined,
      timings: undefined,
      answerBasis: undefined,
      retrieval: undefined,
      generatedImageUrl: undefined,
      error: undefined,
      pending: true,
    } : item));
    try {
      const data = await requestJson<AskResponse>(`/conversations/${activeConversationId}/exchanges/${message.id}`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: cleanQuestion }),
      });
      setConversations((current) => current.map((item) => item.id === message.id ? {
        ...item,
        pending: false,
        answer: data.answer,
        sources: data.sources ?? [],
        totalSeconds: data.timings?.total_s,
        timings: data.timings,
        answerBasis: data.answer_basis,
        retrieval: data.retrieval,
        generatedImageUrl: data.generated_image_id ? generatedImageUrl(data.generated_image_id) : undefined,
      } : item));
      setActiveSources(data.sources ?? []);
      await refreshConversationHistory();
    } catch (error) {
      setConversations(previousMessages);
      setNotice({ tone: 'error', text: error instanceof Error ? error.message : 'The edited prompt could not be saved.' });
    }
  }

  function handleEditKey(event: KeyboardEvent<HTMLTextAreaElement>, message: Conversation) {
    if (event.key === 'Escape') {
      event.preventDefault();
      cancelEditing();
    } else if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault();
      void saveEditedQuestion(message);
    }
  }

  function startNewConversation() {
    setEditingMessageId(null);
    setEditedQuestion('');
    setActiveConversationId(null);
    setConversations([]);
    setActiveSources([]);
    setQuestion('');
    clearPromptImage();
    setMobileLibraryOpen(false);
  }

  async function removeConversation(conversationId: string) {
    const conversation = conversationHistory.find((item) => item.id === conversationId);
    if (!window.confirm(`Delete “${conversation?.title || 'this conversation'}”?`)) return;
    try {
      await requestJson(`/conversations/${conversationId}`, { method: 'DELETE' });
      if (activeConversationId === conversationId) startNewConversation();
      await refreshConversationHistory();
    } catch (error) {
      setNotice({ tone: 'error', text: error instanceof Error ? error.message : 'Could not delete the conversation.' });
    }
  }

  async function removeDocument(source: string) {
    const warning = isAdmin
      ? `Remove “${source}” from the shared library? Every user loses it from search and answers. The file itself is kept.`
      : `Delete “${source}” from your library? This cannot be undone.`;
    if (!window.confirm(warning)) return;
    setDeletingSource(source);
    try {
      const encodedPath = source.split('/').map(encodeURIComponent).join('/');
      const result = await requestJson<{ chunks_removed: number }>(`/documents/${encodedPath}`, { method: 'DELETE' });
      setNotice({ tone: 'success', text: `Removed “${source}” (${result.chunks_removed} passages).` });
      await refreshHealth();
    } catch (error) {
      setNotice({ tone: 'error', text: error instanceof Error ? error.message : 'Could not delete the document.' });
    } finally {
      setDeletingSource(null);
    }
  }

  function submitQuestion(event: FormEvent) {
    event.preventDefault();
    void ask();
  }

  function handleQuestionKey(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault();
      void ask();
    }
  }

  function chooseFile(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0] || null;
    if (!file) return;
    if (!['.pdf', '.txt', '.md'].some((extension) => file.name.toLowerCase().endsWith(extension))) {
      setNotice({ tone: 'error', text: 'Choose a PDF, TXT, or Markdown file.' });
      event.target.value = '';
      return;
    }
    if (file.size > 500 * 1024 * 1024) {
      setNotice({ tone: 'error', text: 'Choose a document no larger than 500 MB.' });
      event.target.value = '';
      return;
    }
    setPendingUpload({ files: [file], skippedUnsupported: 0, skippedOversize: 0 });
  }

  function chooseFolder(event: ChangeEvent<HTMLInputElement>) {
    const selectedFiles = Array.from(event.target.files || []);
    if (!selectedFiles.length) return;

    const relativePath = (file: File) => file.webkitRelativePath || file.name;
    const firstPathParts = relativePath(selectedFiles[0]).split('/');
    const folderName = firstPathParts.length > 1 ? firstPathParts[0] : 'Selected folder';
    const supportedFiles = selectedFiles.filter((file) => ['.pdf', '.txt', '.md'].some((extension) => file.name.toLowerCase().endsWith(extension)));
    const files = supportedFiles.filter((file) => file.size <= 500 * 1024 * 1024);
    const skippedUnsupported = selectedFiles.length - supportedFiles.length;
    const skippedOversize = supportedFiles.length - files.length;

    if (!files.length) {
      setNotice({ tone: 'error', text: `No eligible PDF, TXT, or Markdown files were found in ${folderName}.` });
      event.target.value = '';
      return;
    }

    setPendingUpload({ files, folderName, skippedUnsupported, skippedOversize });
  }

  function closeUploadDialog() {
    setPendingUpload(null);
    if (fileInput.current) fileInput.current.value = '';
    if (folderInput.current) folderInput.current.value = '';
  }

  async function uploadDocument() {
    // Snapshot the selection: the user may close the dialog (clearing pendingUpload) while this keeps running.
    const job = pendingUpload;
    if (!job) return;
    setBusyAction('upload');
    setUploadJob({ selection: job, total: job.files.length, done: 0, current: job.files[0]?.name ?? '', waiting: false });
    const indexed: string[] = [];
    const failures: string[] = [];

    for (const [index, file] of job.files.entries()) {
      setUploadJob((current) => current && { ...current, done: index, current: file.name });
      const body = new FormData();
      body.append('file', file);
      if (job.folderName && file.webkitRelativePath) body.append('relative_path', file.webkitRelativePath);
      const startedAt = Date.now();
      for (let attempt = 0; ; attempt += 1) {
        try {
          const result = await requestJson<{ source: string; pages_with_text: number; chunks_indexed: number }>('/upload', {
            method: 'POST',
            body,
          });
          indexed.push(result.source);
          break;
        } catch (error) {
          // Busy Retry-After is the other holder's lease expiry, not when its import ends, so poll instead.
          const delay = BUSY_RETRY_DELAYS_MS[attempt] ?? BUSY_RETRY_INTERVAL_MS;
          if (error instanceof RequestError && error.status === 429 && error.reason === 'busy' && Date.now() - startedAt + delay <= BUSY_WAIT_BUDGET_MS) {
            setUploadJob((current) => current && { ...current, waiting: true });
            await new Promise((resolve) => setTimeout(resolve, delay));
            continue;
          }
          failures.push(`${file.name}: ${error instanceof Error ? error.message : 'could not be indexed'}`);
          break;
        } finally {
          setUploadJob((current) => current && { ...current, waiting: false });
        }
      }
      setUploadJob((current) => current && { ...current, done: index + 1 });
    }

    if (indexed.length) await refreshHealth();
    if (failures.length) {
      setNotice({ tone: 'error', text: `Indexed ${indexed.length} of ${job.files.length}. ${failures.length} failed. ${failures[0]}` });
    } else if (job.folderName) {
      setNotice({ tone: 'success', text: `${indexed.length} documents from ${job.folderName} were indexed.` });
    } else {
      setNotice({ tone: 'success', text: `${indexed[0]} indexed successfully.` });
    }
    closeUploadDialog();
    setUploadJob(null);
    setBusyAction(null);
  }

  async function indexYoutube(event: FormEvent) {
    event.preventDefault();
    if (!youtubeUrl.trim()) return;
    setBusyAction('youtube');
    try {
      const result = await requestJson<{ videos_indexed?: number; videos_already_indexed?: number; chunks_indexed?: number }>('/index/youtube', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ url: youtubeUrl.trim() }),
      });
      const alreadyIndexed = result.videos_already_indexed ? ` ${result.videos_already_indexed} already in your library.` : '';
      setNotice({ tone: 'success', text: `Indexed ${result.videos_indexed ?? 1} video${result.videos_indexed === 1 ? '' : 's'} and ${result.chunks_indexed ?? 0} passages.${alreadyIndexed}` });
      setYoutubeUrl('');
      setYoutubeOpen(false);
      await refreshHealth();
    } catch (error) {
      setNotice({ tone: 'error', text: error instanceof Error ? error.message : 'The YouTube source could not be indexed.' });
    } finally {
      setBusyAction(null);
    }
  }

  const hasConversation = conversations.length > 0;
  const isAsking = conversations.some((message) => message.pending);

  function resizeEvidenceTo(width: number) {
    evidenceResizedByUser.current = true;
    setContextWidth(clampEvidenceWidth(width, window.innerWidth, sidebarCollapsed, libraryWidth));
  }

  function beginContextResize(event: ResizePointerEvent) {
    if (contextCollapsed || event.button !== 0) return;
    event.currentTarget.dataset.resizeStartX = String(event.clientX);
    event.currentTarget.dataset.resizeStartWidth = String(contextWidth);
    event.currentTarget.setPointerCapture(event.pointerId);
    setContextResizing(true);
  }

  function moveContextResize(event: ResizePointerEvent) {
    if (!event.currentTarget.hasPointerCapture(event.pointerId)) return;
    const startX = Number(event.currentTarget.dataset.resizeStartX);
    const startWidth = Number(event.currentTarget.dataset.resizeStartWidth);
    resizeEvidenceTo(startWidth - (event.clientX - startX));
  }

  function endContextResize(event: ResizePointerEvent) {
    if (event.currentTarget.hasPointerCapture(event.pointerId)) event.currentTarget.releasePointerCapture(event.pointerId);
    setContextResizing(false);
  }

  function handleContextResizeKey(event: KeyboardEvent<HTMLDivElement>) {
    let width = contextWidth;
    if (event.key === 'ArrowLeft') width += EVIDENCE_WIDTH_STEP;
    else if (event.key === 'ArrowRight') width -= EVIDENCE_WIDTH_STEP;
    else if (event.key === 'Home') width = MIN_EVIDENCE_WIDTH;
    else if (event.key === 'End') width = MAX_EVIDENCE_WIDTH;
    else return;
    event.preventDefault();
    resizeEvidenceTo(width);
  }

  function resizeLibraryTo(width: number) {
    libraryResizedByUser.current = true;
    setLibraryWidth(clampLibraryWidth(width, window.innerWidth, contextCollapsed, contextWidth));
  }

  function beginLibraryResize(event: ResizePointerEvent) {
    if (sidebarCollapsed || event.button !== 0) return;
    event.currentTarget.dataset.resizeStartX = String(event.clientX);
    event.currentTarget.dataset.resizeStartWidth = String(libraryWidth);
    event.currentTarget.setPointerCapture(event.pointerId);
    setLibraryResizing(true);
  }

  function moveLibraryResize(event: ResizePointerEvent) {
    if (!event.currentTarget.hasPointerCapture(event.pointerId)) return;
    resizeLibraryTo(Number(event.currentTarget.dataset.resizeStartWidth) + event.clientX - Number(event.currentTarget.dataset.resizeStartX));
  }

  function endLibraryResize(event: ResizePointerEvent) {
    if (event.currentTarget.hasPointerCapture(event.pointerId)) event.currentTarget.releasePointerCapture(event.pointerId);
    setLibraryResizing(false);
  }

  function handleLibraryResizeKey(event: KeyboardEvent<HTMLDivElement>) {
    let width = libraryWidth;
    if (event.key === 'ArrowRight') width += RESIZE_STEP;
    else if (event.key === 'ArrowLeft') width -= RESIZE_STEP;
    else if (event.key === 'Home') width = MIN_LIBRARY_WIDTH;
    else if (event.key === 'End') width = MAX_LIBRARY_WIDTH;
    else return;
    event.preventDefault();
    resizeLibraryTo(width);
  }

  function resizeHistoryTo(height: number) {
    setHistoryHeight(Math.min(historyHeightLimit(window.innerHeight), Math.max(MIN_HISTORY_HEIGHT, height)));
  }

  function beginHistoryResize(event: ResizePointerEvent) {
    if (event.button !== 0) return;
    event.currentTarget.dataset.resizeStartY = String(event.clientY);
    event.currentTarget.dataset.resizeStartHeight = String(historyHeight);
    event.currentTarget.setPointerCapture(event.pointerId);
    setHistoryResizing(true);
  }

  function moveHistoryResize(event: ResizePointerEvent) {
    if (!event.currentTarget.hasPointerCapture(event.pointerId)) return;
    resizeHistoryTo(Number(event.currentTarget.dataset.resizeStartHeight) + event.clientY - Number(event.currentTarget.dataset.resizeStartY));
  }

  function endHistoryResize(event: ResizePointerEvent) {
    if (event.currentTarget.hasPointerCapture(event.pointerId)) event.currentTarget.releasePointerCapture(event.pointerId);
    setHistoryResizing(false);
  }

  function handleHistoryResizeKey(event: KeyboardEvent<HTMLDivElement>) {
    let height = historyHeight;
    if (event.key === 'ArrowDown') height += RESIZE_STEP;
    else if (event.key === 'ArrowUp') height -= RESIZE_STEP;
    else if (event.key === 'Home') height = MIN_HISTORY_HEIGHT;
    else if (event.key === 'End') height = MAX_HISTORY_HEIGHT;
    else return;
    event.preventDefault();
    resizeHistoryTo(height);
  }

  function toggleLibrary() {
    if (window.matchMedia('(max-width: 720px)').matches) {
      setMobileLibraryOpen((open) => !open);
      return;
    }
    setSidebarCollapsed((collapsed) => !collapsed);
  }

  async function viewPassage(source: Source) {
    setPassageViewer({ source, loading: true });
    try {
      const passagePath = source.chunk_id
        ? `/passages/${encodeURIComponent(source.chunk_id)}?source=${encodeURIComponent(source.source)}`
        : `/passages/resolve-legacy?source=${encodeURIComponent(source.source)}&page=${encodeURIComponent(String(source.page || 0))}&preview=${encodeURIComponent(source.preview)}`;
      const passage = await requestJson<Passage>(
        passagePath,
      );
      setPassageViewer({ source, passage, loading: false });
    } catch (error) {
      const message = error instanceof RequestError && error.status >= 500
        ? 'We couldn’t load this passage right now. Please try again later.'
        : error instanceof Error
          ? error.message
          : 'The cited passage could not be loaded.';
      setPassageViewer({
        source,
        loading: false,
        error: message,
      });
    }
  }

  function openCitation(source: Source) {
    const href = sourceHref(source);
    if (source.source_type === 'web' && href) {
      window.open(href, '_blank', 'noopener,noreferrer');
      return;
    }
    void viewPassage(source);
  }

  return (
    <main
      className={`app-shell ${sidebarCollapsed ? 'sidebar-collapsed' : ''} ${contextCollapsed ? 'context-collapsed' : ''} ${contextResizing || libraryResizing ? 'column-resizing' : ''} ${historyResizing ? 'row-resizing' : ''}`}
      style={{ '--library-width': `${sidebarCollapsed ? 0 : libraryWidth}px` } as CSSProperties}
    >
      <aside id="library-sidebar" className={`library-panel ${mobileLibraryOpen ? 'mobile-open' : ''}`} style={{ width: '100%' }}>
        <div
          className="library-resizer"
          role="separator"
          aria-label="Resize library sidebar"
          aria-controls="library-sidebar"
          aria-orientation="vertical"
          aria-valuemin={MIN_LIBRARY_WIDTH}
          aria-valuemax={libraryMaxWidth}
          aria-valuenow={libraryWidth}
          tabIndex={sidebarCollapsed ? -1 : 0}
          title="Drag to resize library sidebar"
          onPointerDown={beginLibraryResize}
          onPointerMove={moveLibraryResize}
          onPointerUp={endLibraryResize}
          onPointerCancel={endLibraryResize}
          onKeyDown={handleLibraryResizeKey}
        />
        <div className="mobile-panel-head">
          <div className="brand">
            <span className="brand-mark">स</span>
            <div><strong>Gyaan Sarthi</strong><span>Grounded study companion</span></div>
          </div>
          <button className="close-panel" type="button" onClick={() => setMobileLibraryOpen(false)} aria-label="Close library">×</button>
        </div>

        <button className="new-chat" type="button" onClick={startNewConversation}>
          <span aria-hidden="true">＋</span> New chat
        </button>

        <div className="history-heading">{isAuthenticated ? 'Recent conversations' : 'Guest session'}</div>
        <div className="conversation-history" aria-label="Saved conversations" style={{ maxHeight: historyHeight }}>
          {conversationHistory.map((conversation) => (
            <div className={`history-item ${activeConversationId === conversation.id ? 'active' : ''}`} key={conversation.id}>
              <button className="history-open" type="button" onClick={() => void loadConversation(conversation.id)} disabled={loadingConversation} title={conversation.title}>
                <span>{conversation.title}</span>
                <small>{conversation.exchange_count} exchange{conversation.exchange_count === 1 ? '' : 's'}</small>
              </button>
              <button className="history-delete" type="button" onClick={() => void removeConversation(conversation.id)} aria-label={`Delete ${conversation.title}`}>×</button>
            </div>
          ))}
          {!conversationHistory.length && (
            <p className="empty-history">
              {isAuthenticated
                ? 'Your conversations will appear here.'
                : 'Questions stay in this tab. Sign in to save conversation history.'}
            </p>
          )}
        </div>

        <div
          className="history-resizer"
          role="separator"
          aria-label="Resize recent conversations and library"
          aria-controls="library-sidebar"
          aria-orientation="horizontal"
          aria-valuemin={MIN_HISTORY_HEIGHT}
          aria-valuemax={historyMaxHeight}
          aria-valuenow={historyHeight}
          tabIndex={0}
          title="Drag to resize recent conversations"
          onPointerDown={beginHistoryResize}
          onPointerMove={moveHistoryResize}
          onPointerUp={endHistoryResize}
          onPointerCancel={endHistoryResize}
          onKeyDown={handleHistoryResizeKey}
        />

        <div className="library-heading">
          <span>{libraryLabel}</span>
          <span className="library-count">{health?.documents?.length ?? '—'}</span>
        </div>

        <div className="document-list">
          {!health && !healthError && <div className="library-loading"><span /><span /><span /></div>}
          {healthError && <button className="inline-error" type="button" onClick={() => void refreshHealth()}>{healthError} <strong>Retry</strong></button>}
          {health?.documents?.map((document) => {
            const href = documentHref(document);
            const content = <>
              <BookIcon youtube={document.source_type === 'youtube'} />
              <span>
                <strong>{document.source}</strong>
                <small>{document.pages ? `${document.pages} pages · ` : ''}{document.chunks} passages</small>
              </span>
            </>;

            const card = href ? (
              <a className="document-card" href={href} title={`Open ${document.source}`} target="_blank" rel="noopener noreferrer">
                {content}
              </a>
            ) : (
              <div className="document-card" title={`${document.source} cannot be opened because its source URL is unavailable.`}>
                {content}
              </div>
            );

            // The delete button sits beside the card, not inside it: a button
            // nested in a link is invalid HTML and confuses screen readers.
            return (
              <div className="document-row" key={document.source}>
                {card}
                {document.deletable && (
                  <button
                    className="document-delete"
                    type="button"
                    onClick={() => void removeDocument(document.source)}
                    disabled={deletingSource !== null}
                    aria-label={`Delete ${document.source}`}
                    title={isAdmin ? 'Remove from the shared library' : 'Delete from your library'}
                  >
                    {deletingSource === document.source ? '…' : '×'}
                  </button>
                )}
              </div>
            );
          })}
          {health?.documents?.length === 0 && <p className="empty-library">{isAuthenticated ? (isAdmin ? 'The shared library is empty. Add a source to make it available to everyone.' : 'Your library is empty. Upload a document to get started.') : 'The shared library is empty.'}</p>}
          {!isAuthenticated && health && <p className="empty-library">Sign in to upload your own documents and save your conversations.</p>}
        </div>

        <div className={`index-status ${healthError ? 'offline' : ''}`}>
          <span className="status-dot" />
          <span>
            <strong>{healthError ? 'Server unavailable' : health ? 'Knowledge base ready' : 'Connecting…'}</strong>
            <small>{health?.total_chunks != null ? `${health.total_chunks} passages indexed` : health ? `Ask a question to search ${libraryPhrase}.` : 'Checking the library'}</small>
          </span>
        </div>
      </aside>

      {mobileLibraryOpen && <button className="mobile-scrim" type="button" aria-label="Close library" onClick={() => setMobileLibraryOpen(false)} />}

      <section className="conversation-panel">
        <header className="conversation-header">
          <div className="conversation-title">
            <button className="sidebar-toggle" type="button" onClick={toggleLibrary} aria-label="Toggle library sidebar" aria-controls="library-sidebar">
              <span /><span /><span />
            </button>
            <div><span className="eyebrow">STUDY WORKSPACE</span><div className="title-line"><h1>Ask your books</h1><AuthSession /></div></div>
            {uploadJob && (
              <button type="button" className="index-progress" onClick={() => setPendingUpload(uploadJob.selection)} aria-live="polite" aria-label={`Indexing ${uploadJob.current}. Show progress`} title="Show indexing progress">
                <span className="index-progress-spinner" aria-hidden="true" />
                <span className="index-progress-text">
                  <strong>{uploadJob.waiting ? 'Waiting for another import…' : `Indexing ${Math.min(uploadJob.done + 1, uploadJob.total)}/${uploadJob.total}`}</strong>
                  <small>{uploadJob.current}</small>
                </span>
                <span className="index-progress-bar" aria-hidden="true"><span style={{ width: `${(uploadJob.done / uploadJob.total) * 100}%` }} /></span>
              </button>
            )}
          </div>
          {isAuthenticated && (
            <div className="header-actions" role="group" aria-label="Manage your library">
              <button type="button" onClick={() => fileInput.current?.click()} disabled={busyAction === 'upload'} aria-label="Upload PDF / TXT / MD" title="Upload PDF / TXT / MD">
                <span aria-hidden="true">↑</span><span className="header-action-label">Upload PDF / TXT / MD</span>
              </button>
              <button type="button" onClick={() => folderInput.current?.click()} disabled={busyAction === 'upload'} aria-label="Upload a folder" title="Upload a folder">
                <span aria-hidden="true">▤</span><span className="header-action-label">Upload a folder</span>
              </button>
              <button type="button" onClick={() => setYoutubeOpen(true)} aria-label="Add YouTube video or playlist" title="Add YouTube video or playlist">
                <span aria-hidden="true">▶</span><span className="header-action-label">Add YouTube video or playlist</span>
              </button>
            </div>
          )}
          <input ref={fileInput} className="visually-hidden" type="file" accept="application/pdf,text/plain,text/markdown,.pdf,.txt,.md" onChange={chooseFile} tabIndex={-1} aria-hidden="true" />
          <input
            ref={(node) => {
              folderInput.current = node;
              if (node) {
                node.setAttribute('webkitdirectory', '');
                node.setAttribute('directory', '');
              }
            }}
            id="folder-upload"
            className="visually-hidden"
            type="file"
            multiple
            onChange={chooseFolder}
            tabIndex={-1}
            aria-hidden="true"
          />
        </header>

        {!hasConversation ? (
          <div className="welcome-state">
            <div className="welcome-seal">अ</div>
          <p className="eyebrow">{isAuthenticated ? 'YOUR INDEXED KNOWLEDGE' : 'SHARED INDEXED KNOWLEDGE'}</p>
            <h2>Read less. Understand more.</h2>
            <p className="welcome-copy">Ask in English or Hindi. Every answer is grounded in {isAuthenticated ? 'your library' : 'the shared library'} and linked back to its source.</p>
            <div className="suggestion-list">
              {suggestions.map((suggestion) => (
                <button key={suggestion} type="button" onClick={() => void ask(suggestion)} disabled={isAsking}>
                  <span>{suggestion}</span><span aria-hidden="true">↗</span>
                </button>
              ))}
            </div>
          </div>
        ) : (
          <div className="conversation-thread" aria-live="polite">
            {conversations.map((message) => (
              <article className="exchange" key={message.id}>
                <div className={`question-bubble ${editingMessageId === message.id ? 'editing' : ''}`}>
                  {editingMessageId === message.id ? (
                    <form onSubmit={(event) => { event.preventDefault(); void saveEditedQuestion(message); }}>
                      <label htmlFor={`edit-${message.id}`}>Edit prompt</label>
                      <textarea
                        id={`edit-${message.id}`}
                        ref={editInput}
                        value={editedQuestion}
                        onChange={(event) => setEditedQuestion(event.target.value)}
                        onKeyDown={(event) => handleEditKey(event, message)}
                        rows={2}
                        maxLength={2000}
                      />
                      <div className="question-edit-actions">
                        <button type="button" onClick={cancelEditing}>Cancel</button>
                        <button type="submit" className="save" disabled={!editedQuestion.trim()}>Save &amp; regenerate</button>
                      </div>
                    </form>
                  ) : (
                    <>
                      <div className="question-label"><span>You</span>{activeConversationId && message.answer && !isAsking && <button type="button" onClick={() => beginEditing(message)} aria-label={`Edit prompt: ${message.question}`} title="Edit prompt"><span aria-hidden="true">✎</span></button>}</div>
                      <p>{message.question}</p>
                    </>
                  )}
                </div>
                <div className="answer-block">
                  <div className="assistant-badge">स</div>
                  <div className="answer-content">
                    <div className="answer-heading"><strong>Gyaan Sarthi</strong>{message.totalSeconds != null && <small>{message.totalSeconds.toFixed(1)}s · {message.sources?.length ?? 0} sources</small>}</div>
                    {isAdmin && message.timings && <LatencyBreakdown timings={message.timings} route={message.retrieval?.route} web={message.answerBasis === 'web'} />}
                    {message.pending && <LoadingAnswer web={message.answerBasis === 'web'} />}
                    {message.error && <div className="answer-error"><strong>I couldn’t answer that.</strong><p>{message.error}</p><button type="button" onClick={() => void ask(message.question, undefined, { useWeb: Boolean(message.requestedWeb), generateImage: Boolean(message.requestedImage) })}>Try again</button></div>}
                    {message.answer && <AnswerMarkdown text={message.answer} sources={message.sources} onCitationClick={(source) => openCitation(source as Source)} />}
                    {message.generatedImageUrl && (
                      <figure className="generated-answer-image">
                        {/* Generated images are served by this app's API, outside the frontend build host. */}
                        {/* eslint-disable-next-line @next/next/no-img-element */}
                        <img src={message.generatedImageUrl} alt={`Generated visual for: ${message.question}`} />
                        <figcaption>AI-generated educational visual</figcaption>
                      </figure>
                    )}
                    {!!message.sources?.length && (
                      <>
                        <button className="show-sources" type="button" onClick={() => setActiveSources(message.sources || [])}>
                          View {message.sources.length} supporting sources <span aria-hidden="true">→</span>
                        </button>
                        <div className="inline-sources">
                          {message.sources.map((source, index) => {
                            const href = sourceHref(source);
                            const content = <><strong>{index + 1}. {locationLabel(source)}</strong><span>{source.source}</span></>;
                            return source.preview
                              ? <button type="button" onClick={() => void viewPassage(source)} aria-label={`View cited passage from ${source.source}`} key={`${source.source}-${index}`}>{content}</button>
                              : href
                                ? <a href={href} target="_blank" rel="noreferrer" aria-label={`Open ${source.source} at ${locationLabel(source)}`} key={`${source.source}-${index}`}>{content}</a>
                                : <div key={`${source.source}-${index}`}>{content}</div>;
                          })}
                        </div>
                      </>
                    )}
                  </div>
                </div>
              </article>
            ))}
            <div ref={threadEnd} />
          </div>
        )}

        <form className="composer-wrap" onSubmit={submitQuestion}>
          <div className="composer">
            {promptImage && (
              <div className="prompt-image-preview">
                {/* A local object URL is safe here and is revoked when removed/sent. */}
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img src={promptImage.previewUrl} alt="Prompt attachment preview" />
                <span>{promptImage.file.name || 'Pasted image'}</span>
                <button type="button" onClick={clearPromptImage} aria-label="Remove attached image" title="Remove image">×</button>
              </div>
            )}
            <textarea value={question} onChange={(event) => setQuestion(event.target.value)} onPaste={isAuthenticated ? pastePromptImage : undefined} onKeyDown={handleQuestionKey} aria-label="Ask a question" placeholder={`Ask a question about ${libraryPhrase}…`} rows={1} maxLength={2000} />
            <div className="composer-footer">
              <div className="composer-tools">
                {isAuthenticated ? (
                  <>
                    <button type="button" onClick={() => promptImageInput.current?.click()} aria-label="Attach image" title="Attach image">⌕</button>
                    <button className={`mode-toggle ${useWebMode ? 'active' : ''}`} type="button" aria-pressed={useWebMode} onClick={() => setUseWebMode((active) => !active)} title="Search the web for this prompt"><span aria-hidden="true">↗</span> Web</button>
                    <button className={`mode-toggle ${generateImageMode ? 'active' : ''}`} type="button" aria-pressed={generateImageMode} onClick={() => setGenerateImageMode((active) => !active)} title="Generate an image with this answer"><span aria-hidden="true">✦</span> Image</button>
                    <span>Choose modes · Enter to send</span>
                  </>
                ) : <span>Guest answers are not saved · Enter to send</span>}
              </div>
              <button className="send-question" type="submit" aria-label="Send question" disabled={!question.trim() || isAsking}>{isAsking ? '…' : '↑'}</button>
            </div>
            <input ref={promptImageInput} className="visually-hidden" type="file" accept="image/png,image/jpeg,image/webp" onChange={choosePromptImage} tabIndex={-1} />
          </div>
          <p>Answers are generated from retrieved passages. Always verify important details.</p>
        </form>
      </section>

      <aside id="evidence-sidebar" className="context-panel" style={{ width: contextWidth }}>
        <div
          className="context-resizer"
          role="separator"
          aria-label="Resize supporting evidence"
          aria-controls="evidence-sidebar"
          aria-orientation="vertical"
          aria-valuemin={MIN_EVIDENCE_WIDTH}
          aria-valuemax={contextMaxWidth}
          aria-valuenow={contextWidth}
          tabIndex={contextCollapsed ? -1 : 0}
          title="Drag to resize supporting evidence"
          onPointerDown={beginContextResize}
          onPointerMove={moveContextResize}
          onPointerUp={endContextResize}
          onPointerCancel={endContextResize}
          onKeyDown={handleContextResizeKey}
        />
        <button
          className="context-toggle"
          type="button"
          onClick={() => setContextCollapsed((collapsed) => !collapsed)}
          aria-controls="evidence-sidebar"
          aria-expanded={!contextCollapsed}
          aria-label={contextCollapsed ? 'Expand supporting evidence' : 'Collapse supporting evidence'}
          title={contextCollapsed ? 'Expand supporting evidence' : 'Collapse supporting evidence'}
        >
          <span aria-hidden="true">{contextCollapsed ? '‹' : '›'}</span>
        </button>
        <div className="context-panel-body">
        {activeSources.length ? (
          <>
            <p className="eyebrow">SUPPORTING EVIDENCE</p>
            <h2>Sources for this answer.</h2>
            <div className="source-list">
              {activeSources.map((source, index) => {
                const href = sourceHref(source);
                const content = (
                  <>
                    <div className="source-card-head"><span>{String(index + 1).padStart(2, '0')}</span><strong>{locationLabel(source)}</strong></div>
                    <h3>{source.video_title || source.source}</h3>
                    <p>{source.preview}</p>
                    <small>{source.source_type === 'youtube' ? 'YouTube transcript' : source.source}</small>
                  </>
                );
                return source.preview
                  ? <button className="source-card" type="button" onClick={() => void viewPassage(source)} aria-label={`View cited passage from ${source.source}`} key={`${source.source}-${index}`}>{content}</button>
                  : href
                    ? <a className="source-card" href={href} target="_blank" rel="noreferrer" aria-label={`Open ${source.source}`} key={`${source.source}-${index}`}>{content}</a>
                    : <article className="source-card" key={`${source.source}-${index}`}>{content}</article>;
              })}
            </div>
          </>
        ) : (
          <>
            <p className="eyebrow">HOW IT WORKS</p>
            <h2>Answers you can trace.</h2>
            <div className="process-list">
              <div><span>01</span><p><strong>Ask naturally</strong><small>Use Hindi or English—just like talking to a tutor.</small></p></div>
              <div><span>02</span><p><strong>Find the evidence</strong><small>The best distinct passages are reranked and fitted to the question.</small></p></div>
              <div><span>03</span><p><strong>Check every source</strong><small>Answers include page numbers, timestamps, and text previews.</small></p></div>
            </div>
            <div className="source-note"><span className="quote-mark">“</span><p>Good answers show their work.</p><small>Source cards will appear here after your first question.</small></div>
          </>
        )}
        </div>
      </aside>

      {passageViewer && (
        <div className="modal-backdrop" role="presentation" onMouseDown={(event) => {
          if (event.target === event.currentTarget) setPassageViewer(null);
        }}>
          <section className="modal passage-modal" role="dialog" aria-modal="true" aria-labelledby="passage-title">
            <button className="modal-close" type="button" onClick={() => setPassageViewer(null)} aria-label="Close passage">×</button>
            <p className="eyebrow">RETRIEVED EVIDENCE</p>
            <h2 id="passage-title">{locationLabel(passageViewer.source)}</h2>
            {sourceHref(passageViewer.source) ? (
              <a
                className="passage-source passage-source-link"
                href={sourceHref(passageViewer.source) || undefined}
                target="_blank"
                rel="noreferrer"
                aria-label={`Open ${passageViewer.source.video_title || passageViewer.source.source} at ${locationLabel(passageViewer.source)}`}
              >
                {passageViewer.source.video_title || passageViewer.source.source}
                <span aria-hidden="true">↗</span>
              </a>
            ) : (
              <p className="passage-source">{passageViewer.source.video_title || passageViewer.source.source}</p>
            )}

            {passageViewer.loading && <div className="passage-loading" role="status"><span /><span /><span /></div>}
            {passageViewer.error && <div className="passage-error"><strong>Passage unavailable</strong><p>{passageViewer.error}</p></div>}
            {passageViewer.passage && (
              <blockquote className="passage-text">{passageViewer.passage.text}</blockquote>
            )}

            <div className="modal-actions">
              <button type="button" className="secondary" onClick={() => setPassageViewer(null)}>Close</button>
              {sourceHref(passageViewer.source) && (
                <a className="primary" href={sourceHref(passageViewer.source) || undefined} target="_blank" rel="noreferrer">
                  Open original at {locationLabel(passageViewer.source)}
                </a>
              )}
            </div>
          </section>
        </div>
      )}

      {pendingUpload && (
        <div className="modal-backdrop" role="presentation">
          <section className="modal" role="dialog" aria-modal="true" aria-labelledby="upload-title">
            <button className="modal-close" type="button" onClick={closeUploadDialog} aria-label="Close">×</button>
            <span className="modal-icon">{pendingUpload.folderName ? 'DIR' : 'DOC'}</span>
            <p className="eyebrow">ADD TO YOUR LIBRARY</p>
            <h2 id="upload-title">{uploadJob ? 'Indexing' : 'Index'} this {pendingUpload.folderName ? 'folder' : 'document'}{uploadJob ? '…' : '?'}</h2>
            <p className="modal-copy">Gyaan Sarthi will extract the text, create searchable passages, and preserve the selected folder path in your local library.</p>
            <div className="selected-file"><BookIcon /><span><strong>{pendingUpload.folderName || pendingUpload.files[0].name}</strong><small>{pendingUpload.folderName ? `${pendingUpload.files.length} supported document${pendingUpload.files.length === 1 ? '' : 's'} (including nested folders)` : `${(pendingUpload.files[0].size / 1024 / 1024).toFixed(1)} MB`}</small></span></div>
            {pendingUpload.folderName && (pendingUpload.skippedUnsupported > 0 || pendingUpload.skippedOversize > 0) && (
              <p className="selection-note">Skipped: {pendingUpload.skippedUnsupported} unsupported, {pendingUpload.skippedOversize} over 500 MB.</p>
            )}
            <div className="modal-actions"><button type="button" className="secondary" onClick={closeUploadDialog}>{uploadJob ? 'Hide' : 'Cancel'}</button><button type="button" className="primary" onClick={() => void uploadDocument()} disabled={busyAction === 'upload'}>{uploadJob ? (uploadJob.waiting ? `Waiting for another import… (${uploadJob.done}/${uploadJob.total})` : `Indexing ${Math.min(uploadJob.done + 1, uploadJob.total)}/${uploadJob.total}…`) : 'Upload & index'}</button></div>
          </section>
        </div>
      )}

      {youtubeOpen && (
        <div className="modal-backdrop" role="presentation">
          <form className="modal" role="dialog" aria-modal="true" aria-labelledby="youtube-title" onSubmit={indexYoutube}>
            <button className="modal-close" type="button" onClick={() => setYoutubeOpen(false)} aria-label="Close">×</button>
            <span className="modal-icon video">▶</span>
            <p className="eyebrow">ADD TO YOUR LIBRARY</p>
            <h2 id="youtube-title">Index a YouTube source</h2>
            <p className="modal-copy">Paste a public video, playlist, or channel URL. Channels import their latest 50 uploads. Available captions will become searchable passages.</p>
            <label className="field-label" htmlFor="youtube-url">YouTube URL</label>
            <input id="youtube-url" type="url" required placeholder="https://www.youtube.com/watch?v=…" value={youtubeUrl} onChange={(event) => setYoutubeUrl(event.target.value)} />
            <div className="modal-actions"><button type="button" className="secondary" onClick={() => setYoutubeOpen(false)} disabled={busyAction === 'youtube'}>Cancel</button><button type="submit" className="primary" disabled={busyAction === 'youtube' || !youtubeUrl.trim()}>{busyAction === 'youtube' ? 'Indexing…' : 'Index source'}</button></div>
          </form>
        </div>
      )}

      {notice && <div className={`toast ${notice.tone}`} role="status"><span>{notice.tone === 'success' ? '✓' : '!'}</span>{notice.text}<button type="button" onClick={() => setNotice(null)} aria-label="Dismiss">×</button></div>}
    </main>
  );
}
