#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 bbport contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""Creates a SuperMedo Server account (Supermedo's fork, github.com/Supermedo/bloodborne_pc:
launcher/bbport_launcher_win.py shadnet_register of 1.9.9, the shadNet Create command) and,
when asked, writes it into supermedo.ini beside run.py (run.py supermedo()).

  bbport-run.exe --run-script scripts\\supermedo_register.py

It asks for the Online ID, the password and the email address; nothing is sent before the last
confirmation. The seamless co-op server (seamless.supermedo.com) takes the same account.
"""
import getpass
import socket
import struct
import sys
from pathlib import Path

SERVER = 'np.supermedo.com:31313'
ERRORS = {3: 'The name or the email address is not valid.', 4: 'Too soon: try again in a minute.',
          11: 'This name is taken.', 12: 'This email provider is not allowed.',
          13: 'An account with this email address exists already.', 23: 'Sign-up is closed.'}


def register(address, npid, password, email, timeout=15):
    """None when the server made the account, else why not (its RegistrationRequest protobuf)."""

    def varint(n):
        out = b''
        while True:
            byte, n = n & 0x7F, n >> 7
            out += bytes([byte | (0x80 if n else 0)])
            if not n:
                return out

    def text(field, value):
        data = value.encode('utf-8')
        return varint(field << 3 | 2) + varint(len(data)) + data if data else b''

    def read(sock, n):
        data = b''
        while len(data) < n:
            chunk = sock.recv(n - len(data))
            if not chunk:
                raise OSError('the server closed the connection')
            data += chunk
        return data

    host, _sep, port = address.rpartition(':')
    proto = text(1, npid) + text(2, password) + text(4, email)
    payload = struct.pack('<I', len(proto)) + proto
    with socket.create_connection((host, int(port)), timeout=timeout) as sock:
        info = read(sock, 15)
        read(sock, struct.unpack_from('<I', info, 3)[0] - 15)  # ServerInfo: the protocol version
        sock.sendall(struct.pack('<BHIQ', 0, 2, 15 + len(payload), 1) + payload)
        reply = read(sock, 16)
    error = reply[15]
    return None if error == 0 else ERRORS.get(error, f'The server said no (error {error}).')


def write_ini(path, npid, password, pool):
    path.write_text('[online]\n'
                    '# 1: online play on SuperMedo Server (this installation only); 0: the launcher\'s settings\n'
                    'enabled = 1\n'
                    '# supermedo: online play (messages, summons, invasions); seamless: seamless co-op (BBSC)\n'
                    f'pool = {pool}\n'
                    f'online_id = {npid}\n'
                    f'password = {password}\n', encoding='utf-8')


def main():
    print(f'SuperMedo Server account ({SERVER})')
    npid = input('Online ID (3-16 letters, digits, - or _): ').strip()
    password = getpass.getpass('Password (not shown): ')
    if password != getpass.getpass('Password again: '):
        print('The passwords differ: nothing was sent.')
        return 1
    email = input('Email address: ').strip()
    if not npid or not password or not email:
        print('Online ID, password and email are all needed: nothing was sent.')
        return 1
    if input(f'Create the account "{npid}" on {SERVER}? [y/N] ').strip().lower() not in ('y', 'yes', 's', 'si', 'sí'):
        print('Nothing was sent.')
        return 1
    try:
        problem = register(SERVER, npid, password, email)
    except (OSError, struct.error) as error:
        print(f'SuperMedo Server could not be reached: {error}')
        return 1
    if problem:
        print(f'Not created: {problem}')
        return 1
    print(f'Account "{npid}" created.')
    ini = Path(__file__).resolve().parent.parent / 'supermedo.ini'
    if input(f'Write it into {ini} (online play on, pool "supermedo")? [Y/n] ').strip().lower() in ('', 'y', 'yes', 's', 'si', 'sí'):
        write_ini(ini, npid, password, 'supermedo')
        print(f'Written. Change pool = seamless there for seamless co-op.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
