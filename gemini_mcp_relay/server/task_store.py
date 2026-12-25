import time
import asyncio
import logging
from typing import Dict, List, Optional, Any

logger = logging.getLogger(__name__)


def _cancel_task_safely(task: Optional[asyncio.Task]) -> bool:
    if task is None or task.done():
        return False
    try:
        running_loop = asyncio.get_running_loop()
    except RuntimeError:
        running_loop = None
    task_loop = task.get_loop()
    if running_loop is task_loop:
        task.cancel()
    else:
        task_loop.call_soon_threadsafe(task.cancel)
    return True

class BufferedTask:
    def __init__(self, task_id: str, ttl_seconds: float = 3600.0):
        self.task_id = task_id
        self.created_at = time.time()
        self.ttl_seconds = ttl_seconds
        self.expires_at = self.created_at + ttl_seconds
        
        # Buffer of streamed events/chunks (in order)
        self.chunks: List[dict] = []
        # Flag indicating if execution has finished
        self.is_completed: bool = False
        # Flag indicating if a background worker has already been launched for this task
        self.is_started: bool = False
        self.error: Optional[str] = None
        
        # Async event to notify waiting WebSocket subscribers of new chunks
        self.update_event: asyncio.Event = asyncio.Event()
        # Cooperative graceful-stop signal (finish in-flight tool calls, skip next LLM turn)
        self.stop_event: asyncio.Event = asyncio.Event()
        self.steered: bool = False
        # Hard/explicit cancel state (triggered only on explicit user Stop)
        self.cancel_event: asyncio.Event = asyncio.Event()
        self.cancelled: bool = False
        self.worker_task: Optional[asyncio.Task] = None
        # Acknowledgements from client: set of chunk indices or "done"
        self.acked_indices: set[int] = set()
        self.is_acked_by_client: bool = False

    def request_stop(self, steered: bool = True):
        """Request a graceful stop at the next logical boundary."""
        if steered:
            self.steered = True
        self.stop_event.set()
        self.update_event.set()
        self.update_event = asyncio.Event()

    def request_cancel(self) -> bool:
        """Immediately cancel an active task (used ONLY on explicit user Stop)."""
        if self.is_completed:
            return False
        self.cancelled = True
        self.cancel_event.set()
        self.stop_event.set()
        self.update_event.set()
        self.update_event = asyncio.Event()
        if self.worker_task is not None and not self.worker_task.done():
            _cancel_task_safely(self.worker_task)
        return True

    def add_chunk(self, chunk_data: dict):
        self.chunks.append(chunk_data)
        self.update_event.set()
        self.update_event = asyncio.Event()

    def complete(self):
        self.is_completed = True
        self.update_event.set()
        self.update_event = asyncio.Event()

    def fail(self, error_message: str):
        self.error = error_message
        self.is_completed = True
        self.update_event.set()
        self.update_event = asyncio.Event()

    def acknowledge(self, chunk_idx: Optional[int] = None, final: bool = False):
        if chunk_idx is not None:
            self.acked_indices.add(chunk_idx)
        if final:
            self.is_acked_by_client = True

    def is_expired(self) -> bool:
        return time.time() > self.expires_at


class TaskStore:
    def __init__(self, default_ttl: float = 3600.0):
        self.default_ttl = default_ttl
        self.tasks: Dict[str, BufferedTask] = {}
        self._lock = asyncio.Lock()

    async def get_or_create(self, task_id: str) -> BufferedTask:
        async with self._lock:
            self._cleanup_expired()
            if task_id not in self.tasks:
                self.tasks[task_id] = BufferedTask(task_id, self.default_ttl)
                logger.info(f"📦 [TaskStore] Created buffered task '{task_id}' (TTL: {self.default_ttl}s)")
            return self.tasks[task_id]

    async def get(self, task_id: str) -> Optional[BufferedTask]:
        async with self._lock:
            self._cleanup_expired()
            return self.tasks.get(task_id)

    async def remove(self, task_id: str):
        async with self._lock:
            if task_id in self.tasks:
                del self.tasks[task_id]
                logger.info(f"🗑️ [TaskStore] Removed acknowledged task '{task_id}'")

    def _cleanup_expired(self):
        now = time.time()
        expired_ids = [
            tid for tid, task in self.tasks.items()
            if task.is_expired() or (task.is_completed and task.is_acked_by_client and now > task.created_at + 300)
        ]
        for tid in expired_ids:
            del self.tasks[tid]
            logger.info(f"🧹 [TaskStore] Expired task '{tid}' evicted from memory")


class ActiveRequestHandle:
    def __init__(self, request_id: str, task: asyncio.Task):
        self.request_id = request_id
        self.task = task
        self.cancel_event = asyncio.Event()
        self.created_at = time.time()


class ActiveRequestRegistry:
    """
    Tracks active HTTP/streaming/WS requests by explicit request_id so that an
    explicit cancel request aborts the running asyncio.Task immediately, while
    plain network disconnects never cancel it.
    """
    def __init__(self, cancelled_ttl: float = 60.0):
        self._requests: Dict[str, ActiveRequestHandle] = {}
        self._recently_cancelled: Dict[str, float] = {}
        self._cancelled_ttl = cancelled_ttl

    def _prune_cancelled(self):
        now = time.time()
        expired = [rid for rid, ts in self._recently_cancelled.items() if now - ts > self._cancelled_ttl]
        for rid in expired:
            del self._recently_cancelled[rid]

    def register(self, request_id: Optional[str], task: Optional[asyncio.Task]) -> Optional[ActiveRequestHandle]:
        if not request_id or task is None:
            return None
        self._prune_cancelled()
        if request_id in self._recently_cancelled:
            return None
        handle = ActiveRequestHandle(request_id, task)
        self._requests[request_id] = handle
        return handle

    def unregister(self, request_id: Optional[str], task: Optional[asyncio.Task] = None):
        if not request_id:
            return
        existing = self._requests.get(request_id)
        if existing is not None and (task is None or existing.task is task):
            del self._requests[request_id]

    def is_cancelled(self, request_id: Optional[str]) -> bool:
        if not request_id:
            return False
        self._prune_cancelled()
        return request_id in self._recently_cancelled

    def cancel(self, request_id: str) -> str:
        self._prune_cancelled()
        self._recently_cancelled[request_id] = time.time()
        handle = self._requests.get(request_id)
        if handle is None:
            return "not_found"
        handle.cancel_event.set()
        if not handle.task.done():
            _cancel_task_safely(handle.task)
            return "cancelled"
        return "already_completed"


# Global singleton instances
task_store = TaskStore(default_ttl=3600.0)
active_requests = ActiveRequestRegistry()
