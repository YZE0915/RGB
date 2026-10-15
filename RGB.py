#!/usr/bin/env python3
"""RGB industrial camera detector entry point."""

import signal

from color_linux_ubuntu22 import Color3YoloSaveApp


if __name__ == '__main__':
    app = Color3YoloSaveApp()

    def request_shutdown(signum, _frame):
        print(f'[APP] received signal {signum}; releasing cameras gracefully', flush=True)
        app.running = False

    signal.signal(signal.SIGTERM, request_shutdown)
    app.run()
