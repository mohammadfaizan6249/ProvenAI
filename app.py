"""Streamlit entrypoint for the ProvenAI dashboard."""

from __future__ import annotations

import os

from provenai.apps.streamlit_app import main
from provenai.utils.env import load_dotenv


if __name__ == "__main__":
    load_dotenv()
    os.environ.setdefault("STREAMLIT_SERVER_FILE_WATCHER_TYPE", "none")
    main()
