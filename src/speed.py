"""Prints the car's speed live while you drive.

Start the game with src\\launch_game.ps1 first, then run:
    .venv\\Scripts\\python.exe src\\speed.py
Stop with Ctrl+C.
"""

import socket
import struct

from tminterface.structs import SimStateData

HOST = "127.0.0.1"  # this computer
PORT = 8478         # the plugin's "apartment number"

# Messages the plugin sends to us
RUN_STEP = 1
CHECKPOINT_CHANGED = 2
LAP_CHANGED = 3
ON_CONNECT = 5

# Messages we send to the plugin
GET_STATE = 9
SHUTDOWN = 13

PRINT_EVERY_MS = 100


def read_bytes(sock, count):
    """Wait until exactly `count` bytes have arrived, then return them."""
    data = b""
    while len(data) < count:
        try:
            chunk = sock.recv(count - len(data))
        except socket.timeout:
            continue  # nothing yet (e.g. we are in a menu), keep waiting
        if chunk == b"":
            raise ConnectionError("The game closed the connection.")
        data += chunk
    return data


def read_int(sock):
    """Read 4 bytes and turn them into a number."""
    return struct.unpack("i", read_bytes(sock, 4))[0]


def send_int(sock, number):
    """Turn a number into 4 bytes and send them."""
    sock.sendall(struct.pack("i", number))


def get_state(sock):
    """Ask the plugin for everything it knows about the car right now."""
    send_int(sock, GET_STATE)
    length = read_int(sock)
    return SimStateData(read_bytes(sock, length))


def main():
    sock = socket.socket()
    sock.connect((HOST, PORT))
    sock.settimeout(0.5)  # wake up regularly so Ctrl+C works
    print("Connected. Start driving! (Ctrl+C to stop)")

    try:
        while True:
            message = read_int(sock)

            if message == RUN_STEP:
                race_time = read_int(sock)
                if race_time % PRINT_EVERY_MS == 0:
                    state = get_state(sock)
                    print(f"{race_time / 1000:7.1f} s   {state.display_speed:4d} km/h")

            elif message in (CHECKPOINT_CHANGED, LAP_CHANGED):
                current = read_int(sock)
                target = read_int(sock)
                name = "Checkpoint" if message == CHECKPOINT_CHANGED else "Lap"
                print(f"--- {name} {current}/{target} ---")

            elif message != ON_CONNECT:
                raise ValueError(f"Unknown message from the plugin: {message}")

            # The game is paused until we answer with the same number.
            send_int(sock, message)

    except KeyboardInterrupt:
        print("Stopped.")
        send_int(sock, SHUTDOWN)
    finally:
        sock.close()


if __name__ == "__main__":
    main()
