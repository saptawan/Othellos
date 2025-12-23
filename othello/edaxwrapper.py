import subprocess
import numpy as np

class EdaxEngine:
    """
    Thin wrapper around the Edax command-line engine.

    It assumes Edax uses '>' as prompt and accepts:
      - 'setboard <board-string>'
      - 'go'
      - 'quit'
    """

    def __init__(self, edax_cmd='./lEdax-x64-modern', edax_args='-q', cwd=None):
        """
        edax_cmd  : path to Edax binary, e.g. './lEdax-x64-modern'
        edax_args : extra arguments, e.g. '-q -l 10 -book-file data/book_good.dat'
        cwd       : working directory (if you want to run inside edax/bin)
        """
        cmd = [edax_cmd] + [a for a in edax_args.split(' ') if a]
        self.process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,          # text mode: str in/out
            bufsize=1,
            cwd=cwd,
        )
        # Edax prints a banner and a first '>' prompt; eat that.
        self._read_until_prompt()

    # ---------- low-level IO ----------

    def _send(self, line: str):
        """Send a single command line to Edax."""
        self.process.stdin.write(line + '\n')
        self.process.stdin.flush()

    def _read_until_prompt(self) -> str:
        """Read from stdout until we see '>' (Edax prompt)."""
        out_chars = []
        while True:
            c = self.process.stdout.read(1)
            if not c:  # EOF
                break
            if c == '>':
                break
            out_chars.append(c)
        return ''.join(out_chars)

    # ---------- high-level commands ----------

    def set_board(self, edax_position: str):
        """
        Tell Edax to use a given position.
        edax_position is the 'XXXXXXXX... X' string (board + side).
        """
        self._send(f'setboard {edax_position}')
        self._read_until_prompt()

    def get_move_token(self) -> str:
        """
        Ask Edax to play ('go') and return a move token like 'F5' or 'PS'.

        Returns:
            - 'F5' (letter+digit) for a normal move
            - 'PS' if Edax chooses to pass
        """
        self._send('go')
        out = self._read_until_prompt()

        # Edax usually prints a line with the best move as last token; be robust:
        tokens = out.replace('\r', ' ').replace('\n', ' ').split()
        move_token = None

        for tok in reversed(tokens):
            tok = tok.strip()
            if not tok:
                continue
            up = tok.upper()
            # common pass encodings
            if up in ('PS', 'PA', 'PASS'):
                return 'PS'
            # normal move like F5 (A-H + 1-8)
            if len(up) == 2 and up[0] in 'ABCDEFGH' and up[1] in '12345678':
                move_token = up
                break

        if move_token is None:
            raise RuntimeError(f'Could not parse Edax move from output: {out!r}')
        return move_token

    def close(self):
        try:
            self._send('quit')
        except Exception:
            pass
        if self.process is not None:
            try:
                self.process.terminate()
            except Exception:
                pass
            self.process = None

    def __del__(self):
        self.close()
