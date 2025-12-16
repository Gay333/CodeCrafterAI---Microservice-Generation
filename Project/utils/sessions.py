import uuid
import threading

class SessionManager:
    def __init__(self):
        # Each session gets:
        # - state
        # - threads
        # - progress info
        self.sessions = {}

    # -----------------------------------
    # SESSION CREATION
    # -----------------------------------
    def create_session(self, session_id=None):
        if session_id is None:
            session_id = str(uuid.uuid4())

        self.sessions[session_id] = {
            "state": {},
            "threads": [],
            "progress": {
                "value": 0,
                "message": "Not started"
            }
        }
        return session_id

    # Ensures the session exists (for Streamlit reruns)
    def _ensure_session(self, session_id):
        if session_id not in self.sessions:
            self.sessions[session_id] = {
                "state": {},
                "threads": [],
                "progress": {
                    "value": 0,
                    "message": "Recovered session"
                }
            }
        return self.sessions[session_id]

    # -----------------------------------
    # STATE MANAGEMENT
    # -----------------------------------
    def get_session_state(self, session_id):
        return self._ensure_session(session_id)["state"]

    def update_state(self, session_id, key, value):
        session = self._ensure_session(session_id)
        session["state"][key] = value

    # -----------------------------------
    # PROGRESS MANAGEMENT
    # -----------------------------------
    def update_progress(self, session_id, value, message):
        session = self._ensure_session(session_id)
        session["progress"]["value"] = value
        session["progress"]["message"] = message

    def get_progress(self, session_id):
        session = self._ensure_session(session_id)
        return session["progress"]["value"], session["progress"]["message"]

    # -----------------------------------
    # THREAD MANAGEMENT
    # -----------------------------------
    def start_thread(self, session_id, target, *args):
        session = self._ensure_session(session_id)

        thread = threading.Thread(target=target, args=args)
        thread.start()

        session["threads"].append(thread)
        return thread

    def wait_for_threads(self, session_id):
        session = self._ensure_session(session_id)
        for thread in session["threads"]:
            thread.join()
