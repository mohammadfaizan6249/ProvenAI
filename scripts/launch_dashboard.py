"""Launch the main Streamlit dashboard."""

from __future__ import annotations

import os
import sys


def main() -> None:
    """Launch the Streamlit dashboard through the Streamlit CLI."""
    from provenai.utils.env import load_dotenv
    from streamlit.web import cli as stcli

    load_dotenv()

    # Avoid Streamlit's module watcher probing optional transformer submodules
    # such as torchvision-backed image processors that are irrelevant here.
    os.environ.setdefault("STREAMLIT_SERVER_FILE_WATCHER_TYPE", "none")
    sys.argv = [
        "streamlit",
        "run",
        "src/provenai/apps/streamlit_app.py",
        "--client.toolbarMode=developer",
        "--ui.hideTopBar=false",
    ]
    raise SystemExit(stcli.main())


if __name__ == "__main__":
    main()
