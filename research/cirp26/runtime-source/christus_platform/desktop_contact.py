"""Local communication port for a question selected during an internal turn."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time
import urllib.request
from collections import Counter


def previous_responses(db, evidence):
    """Retrieve observed preferences from prior invitations sharing a memory."""
    examples = []
    for row in db.execute("SELECT r.value,m.citations_json,m.state_json FROM messages m "
                          "JOIN meta r ON r.key='response:subject_request:'||"
                          "json_extract(m.state_json,'$.event_id') WHERE m.source='subject_request'"):
        overlap = len(set(evidence).intersection(json.loads(row[1])))
        if overlap:
            examples.append((overlap, row[0], json.loads(row[2])["event_id"]))
    if not examples:
        return {}
    best = max(row[0] for row in examples)
    return {event: action for n, action, event in examples if n == best}


def deliver(store, session_id, event_id, text, evidence_ids):
    """Commit the message before notifying. One delivery record per cognitive event."""
    key = "subject_request:" + event_id
    now = time.time()
    with sqlite3.connect(store.path, timeout=15) as db:
        past = previous_responses(db, evidence_ids)
        responses = Counter(past.values())
        if responses["defer"] > responses["reply"]:
            return {"status": "deferred", "contextually_related_responses": past}
        if not db.execute("INSERT OR IGNORE INTO meta(key,value) VALUES(?,?)",
                          (key, session_id)).rowcount:
            return "already_recorded"
        db.execute("INSERT OR IGNORE INTO sessions VALUES(?,?,?,?,?)",
                   (session_id, "local-user", "Christus 主动交流", now, now))
        db.execute("UPDATE sessions SET updated_at=? WHERE id=?", (now, session_id))
        db.execute("INSERT INTO messages(session_id,role,text,source,state_json,citations_json,created_at)"
                   " VALUES(?,?,?,?,?,?,?)", (session_id, "assistant", text, "subject_request",
                   json.dumps({"event_id": event_id, "related_responses": past}), json.dumps(evidence_ids), now))
    subprocess.Popen([sys.executable, str(Path(__file__).resolve()), str(store.path), key,
                      os.environ.get("CHRISTUS_PORT", "8765")],
                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return "window_requested"


def window(path, key, port):
    import tkinter as tk
    from threading import Thread
    from queue import Empty, Queue
    with sqlite3.connect(path) as db:
        sid = db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()[0]
        event = key.removeprefix("subject_request:")
        message = db.execute("SELECT text FROM messages WHERE session_id=? AND source='subject_request'"
                             " AND json_extract(state_json,'$.event_id')=?", (sid, event)).fetchone()[0]
    root = tk.Tk()
    root.title("Christus")
    root.geometry("530x340")
    label = tk.Message(root, text=message, width=485, justify="left")
    label.pack(fill="both", expand=True, padx=20, pady=10)
    entry = tk.Text(root, height=3, wrap="word")
    entry.pack(fill="x", padx=20)
    responses = Queue()

    def record_response(action):
        with sqlite3.connect(path, timeout=15) as db:
            db.execute("INSERT OR REPLACE INTO meta VALUES(?,?)", ("response:" + key, action))

    def send():
        answer = entry.get("1.0", "end").strip()
        if not answer:
            return
        button.configure(state="disabled")
        def post():
            try:
                body = json.dumps({"text": answer, "session_id": sid}).encode()
                req = urllib.request.Request(f"http://127.0.0.1:{int(port)}/api/chat", body,
                                             {"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=300) as response:
                    responses.put((True, json.load(response)["reply"]))
            except Exception as error:
                responses.put((False, str(error)))
        Thread(target=post, daemon=True).start()
        root.after(200, receive)

    def receive():
        try:
            ok, text = responses.get_nowait()
        except Empty:
            root.after(200, receive)
            return
        label.configure(text=text)
        if ok:
            record_response("reply")
            entry.delete("1.0", "end")
        button.configure(state="normal")

    button = tk.Button(root, text="回复", command=send)
    button.pack(pady=8)
    def defer():
        record_response("defer")
        root.destroy()
    tk.Button(root, text="类似话题暂缓联系", command=defer).pack()
    def acknowledge():
        with sqlite3.connect(path, timeout=15) as db:
            db.execute("INSERT OR REPLACE INTO meta VALUES(?,?)", ("shown:" + key, str(time.time())))
    root.after_idle(acknowledge)
    root.mainloop()


if __name__ == "__main__":
    window(*sys.argv[1:])
