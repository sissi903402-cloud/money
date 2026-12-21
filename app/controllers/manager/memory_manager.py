from queue import Empty, Queue
from typing import Dict

from app.controllers.manager.base_manager import TaskManager


class InMemoryTaskManager(TaskManager):
    def create_queue(self):
        return Queue(maxsize=self.max_queued_tasks)

    def enqueue(self, task: Dict):
        self.queue.put(task)

    def dequeue(self):
        return self.queue.get()

    def is_queue_empty(self):
        return self.queue.empty()

    def queue_size(self):
        return self.queue.qsize()

    def _remove_queued_task(self, task_id: str) -> Dict | None:
        removed = None
        retained = []
        while True:
            try:
                entry = self.queue.get_nowait()
            except Empty:
                break
            self.queue.task_done()
            entry_task_id = entry.get("kwargs", {}).get("task_id")
            if removed is None and entry_task_id == task_id:
                removed = entry
            else:
                retained.append(entry)

        for entry in retained:
            self.queue.put_nowait(entry)
        return removed
