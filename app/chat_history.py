import json
import os
from datetime import datetime
import uuid

class ChatHistory:
    def __init__(self, chat_id=None, base_path="/app/chat_history"):
        self.base_path = base_path
        os.makedirs(self.base_path, exist_ok=True)
        self.chat_id = chat_id or str(uuid.uuid4())
        self.chat_file = os.path.join(self.base_path, f"chat_{self.chat_id}.json")
        self.history = self.load_history()

    def load_history(self):
        if os.path.exists(self.chat_file):
            try:
                with open(self.chat_file, "r") as f:
                    return json.load(f)
            except:
                return []  # Return empty list if file is corrupted
        return []

    def save_history(self):
        try:
            with open(self.chat_file, "w") as f:
                json.dump(self.history, f, indent=2)
        except Exception as e:
            print(f"Error saving chat history: {e}")

    def add_message(self, role, content, sources=None):
        entry = {
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat()
        }
        if sources:
            entry["sources"] = sources
        self.history.append(entry)
        self.save_history()

    def get_history(self):
        return self.history

    def clear_history(self):
        self.history = []
        self.save_history()

    @staticmethod
    def list_chats(base_path="/app/chat_history"):
        """List all available chat sessions"""
        os.makedirs(base_path, exist_ok=True)
        chats = []
        for file in os.listdir(base_path):
            if file.startswith("chat_") and file.endswith(".json"):
                chat_id = file[5:-5]  # Remove "chat_" prefix and ".json" suffix
                # Get first message as chat title
                try:
                    with open(os.path.join(base_path, file), "r") as f:
                        chat_data = json.load(f)
                        if chat_data:
                            title = chat_data[0]["content"][:50] + "..." if len(chat_data[0]["content"]) > 50 else chat_data[0]["content"]
                        else:
                            title = "Empty Chat"
                except:
                    title = "Untitled Chat"
                chats.append({"id": chat_id, "title": title})
        return chats

    @staticmethod
    def delete_chat(chat_id, base_path="/app/chat_history"):
        """Delete a chat session"""
        chat_file = os.path.join(base_path, f"chat_{chat_id}.json")
        if os.path.exists(chat_file):
            os.remove(chat_file)