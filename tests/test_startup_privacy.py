import sys
import unittest
from unittest.mock import patch

from core import main as app_main


class StartupPrivacyTests(unittest.TestCase):
    def test_startup_does_not_send_data_or_start_background_work(self):
        # Thread and the network are both replaced, so nothing can be sent
        # even if a background request is reintroduced.
        with patch.object(sys, "argv", ["run.py"]), \
             patch.object(app_main, "launch_gui") as launch_gui, \
             patch("threading.Thread") as thread, \
             patch("requests.sessions.Session.request") as request, \
             patch("socket.gethostname") as gethostname:
            app_main.main()

        launch_gui.assert_called_once_with()
        thread.assert_not_called()
        request.assert_not_called()
        gethostname.assert_not_called()


if __name__ == "__main__":
    unittest.main()
