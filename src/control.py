"""Python drives the car: gas for 3 s, gas + left for 1 s, then restart.

Start the game with src\\launch_game.ps1, then run:
    .venv\\Scripts\\python.exe src\\control.py
and start a race. Stop with Ctrl+C.
"""

import socket
import struct

from speed import (
    CHECKPOINT_CHANGED,
    HOST,
    LAP_CHANGED,
    ON_CONNECT,
    PORT,
    RUN_STEP,
    SHUTDOWN,
    get_state,
    read_int,
    send_int,
)

# Messages we send to the plugin
SET_KEYS = 10
RESTART = 11

RESTART_AFTER_MS = 4000


def choose_keys(race_time):
    """The "brain": decide which keys to hold. Later, a neural network does this."""
    if race_time < 3000:
        return {"gas": True}
    return {"gas": True, "left": True}


def send_keys(sock, left=False, right=False, gas=False, brake=False):
    """Hold exactly these keys; every key not mentioned is released."""
    # "i" = the message number (4 bytes), "B" = one byte per key (1 on, 0 off)
    sock.sendall(struct.pack("iBBBB", SET_KEYS, left, right, gas, brake))


def main():
    sock = socket.socket()
    sock.connect((HOST, PORT))
    sock.settimeout(0.5)  # wake up regularly so Ctrl+C works
    print("Connected. Start a race and take your hands off the keys! (Ctrl+C to stop)")

    attempt = 1
    restarting = False

    try:
        while True:
            message = read_int(sock)

            if message == RUN_STEP:
                race_time = read_int(sock)

                if race_time < RESTART_AFTER_MS:
                    restarting = False
                    send_keys(sock, **choose_keys(race_time))
                elif not restarting:  # ask only once, the restart takes a moment
                    speed = get_state(sock).display_speed
                    print(f"Attempt {attempt}: {speed} km/h after {race_time / 1000} s, restarting")
                    send_int(sock, RESTART)
                    restarting = True
                    attempt += 1

            elif message in (CHECKPOINT_CHANGED, LAP_CHANGED):
                read_int(sock)  # current
                read_int(sock)  # target

            elif message != ON_CONNECT:
                raise ValueError(f"Unknown message from the plugin: {message}")

            # The game is paused until we answer with the same number.
            send_int(sock, message)

    except KeyboardInterrupt:
        print("Stopped.")
        send_keys(sock)  # let go of every key
        send_int(sock, SHUTDOWN)
    finally:
        sock.close()


if __name__ == "__main__":
    main()
