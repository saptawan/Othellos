import numpy as np
import subprocess

class RandomPlayer():
    def __init__(self, game):
        self.game = game

    def play(self, board):
        a = np.random.randint(self.game.getActionSize())
        valids = self.game.getValidMoves(board, 1)
        while valids[a]!=1:
            a = np.random.randint(self.game.getActionSize())
        return a


class HumanOthelloPlayer():
    def __init__(self, game):
        self.game = game

    def play(self, board):
        # display(board)
        valid = self.game.getValidMoves(board, 1)
        for i in range(len(valid)):
            if valid[i]:
                print("[", int(i/self.game.n), int(i%self.game.n), end="] ")
        while True:
            input_move = input()
            input_a = input_move.split(" ")
            if len(input_a) == 2:
                try:
                    x,y = [int(i) for i in input_a]
                    if ((0 <= x) and (x < self.game.n) and (0 <= y) and (y < self.game.n)) or \
                            ((x == self.game.n) and (y == 0)):
                        a = self.game.n * x + y if x != -1 else self.game.n ** 2
                        if valid[a]:
                            break
                except ValueError:
                    # Input needs to be an integer
                    'Invalid integer'
            print('Invalid move')
        return a


class GreedyOthelloPlayer():
    def __init__(self, game):
        self.game = game

    def play(self, board):
        valids = self.game.getValidMoves(board, 1)
        candidates = []
        for a in range(self.game.getActionSize()):
            if valids[a]==0:
                continue
            nextBoard, _ = self.game.getNextState(board, 1, a)
            score = self.game.getScore(nextBoard, 1)
            candidates += [(-score, a)]
        candidates.sort()
        return candidates[0][1]

class GTPOthelloPlayer():
    """
    Player that plays with Othello programs using the Go Text Protocol.
    """

    # The colours are reversed as the Othello programs seems to have the board setup with the opposite colours
    player_colors = {
        -1: "white",
         1: "black",
    }

    def __init__(self, game, gtpClient):
        """
        Input:
            game: the game instance
            gtpClient: list with the command line arguments to start the GTP client with.
                       The first argument should be the absolute path to the executable.
        """
        self.game = game
        self.gtpClient = gtpClient

    def startGame(self):
        """
        Should be called before the game starts in order to setup the board.
        """
        self._currentPlayer = 1 # Arena does not notify players about their colour so we need to keep track here
        self._process = subprocess.Popen(self.gtpClient, bufsize = 0, stdin = subprocess.PIPE, stdout = subprocess.PIPE)
        self._sendCommand("boardsize " + str(self.game.n))
        self._sendCommand("clear_board")

    def endGame(self):
        """
        Should be called after the game ends in order to clean-up the used resources.
        """
        if hasattr(self, "_process") and self._process is not None:
            self._sendCommand("quit")
            # Waits for the client to terminate gracefully for 10 seconds. If it does not - kills it.
            try:
                self._process.wait(10)
            except (subprocessTimeoutExpired):
                self._process.kill()
            self._process = None

    def notify(self, board, action):
        """
        Should be called after the opponent turn. This way we can update the GTP client with the opponent move.
        """
        color = GTPOthelloPlayer.player_colors[self._currentPlayer]
        move = self._convertActionToMove(action)
        self._sendCommand("play {} {}".format(color, move))
        self._switchPlayers()

    def play(self, board):
        color = GTPOthelloPlayer.player_colors[self._currentPlayer]
        move = self._sendCommand("genmove {}".format(color))
        action = self._convertMoveToAction(move)
        self._switchPlayers()
        return action

    def _switchPlayers(self):
        self._currentPlayer = -self._currentPlayer

    def _convertActionToMove(self, action):
        if action < self.game.n ** 2:
            row, col = int(action / self.game.n), int(action % self.game.n)
            return "{}{}".format(chr(ord("A") + col), row + 1)
        else:
            return "PASS"

    def _convertMoveToAction(self, move):
        if move != "PASS":
            col, row = ord(move[0]) - ord('A'), int(move[1:])
            return (row - 1) * self.game.n + col
        else:
            return self.game.n ** 2

    def _sendCommand(self, cmd):
        self._process.stdin.write(cmd.encode() + b"\n")

        response = ""
        while True:
            line = self._process.stdout.readline().decode()
            if line == "\n":
                if response:
                    break  # Empty line means end of the response is reached
                else:
                    continue  # Ignoring leading empty lines
            response += line

        # If the first character of the response is '=', then is success. '?' is error.
        if response.startswith("="):
            # Some clients return uppercase other lower case.
            # Normalizing to uppercase in order to simplify handling.
            return response[1:].strip().upper()
        else:
            raise Exception("Error calling GTP client: {}".format(response[1:].strip()))

    def __call__(self, game):
        return self.play(game)
    
# make sure EdaxEngine is imported / defined above
# from edax_engine import EdaxEngine  # if in separate file




import os
class EdaxEngine:
    def __init__(self, edax_dir, edax_args="-q -l 10"):
        self.edax_dir = edax_dir
        self.edax_args = edax_args
        self._start_process()

    def _start_process(self):
        old_cwd = os.getcwd()
        os.chdir(self.edax_dir)
        cmd = ["./lEdax-x86-64"] + self.edax_args.split()
        self.process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        # Try to read banner / prompt
        out = self._read_until_prompt()
        os.chdir(old_cwd)

        # If Edax already died, show its stderr
        if self.process.poll() is not None:
            err = self.process.stderr.read()
            raise RuntimeError(
                f"Edax died during startup (code {self.process.returncode}).\n"
                f"Command: {cmd}\n"
                f"Stderr:\n{err}"
            )

    def _read_until_prompt(self):
        # Read until '>' like original code
        chars = []
        while True:
            c = self.process.stdout.read(1)
            if not c:  # EOF
                break
            if c == '>':
                break
            chars.append(c)
        return ''.join(chars)

    def _send(self, line: str):
        # Check if process is still alive
        if self.process.poll() is not None:
            err = self.process.stderr.read()
            raise RuntimeError(
                f"Edax process is not alive (code {self.process.returncode}).\n"
                f"Tried to send: {line}\n"
                f"Stderr:\n{err}"
            )
        try:
            self.process.stdin.write(line + "\n")
            self.process.stdin.flush()
        except BrokenPipeError:
            err = self.process.stderr.read()
            raise RuntimeError(
                f"Broken pipe writing to Edax (it probably crashed).\n"
                f"Tried to send: {line}\n"
                f"Stderr:\n{err}"
            )

    def reset(self, board, player_to_move):
        from . import othello  # or wherever your othello.py is
        s = othello.to_edax_str(board, player_to_move)
        self._send(f"setboard {s}")
        self._read_until_prompt()

    def set_board(self, edax_position: str):
        self._send(f'setboard {edax_position}')
        self._read_until_prompt()

    def get_move_token(self) -> str:
        self._send('go')
        out = self._read_until_prompt()

        tokens = out.replace('\r', ' ').replace('\n', ' ').split()
        move_token = None

        for tok in reversed(tokens):
            tok = tok.strip()
            if not tok:
                continue
            up = tok.upper()
            if up in ('PS', 'PA', 'PASS'):
                return 'PS'
            if len(up) == 2 and up[0] in 'ABCDEFGH' and up[1] in '12345678':
                move_token = up
                break

        if move_token is None:
            raise RuntimeError(f'Could not parse Edax move from output: {out!r}')
        return move_token
    
    def close(self):
        proc = getattr(self, "process", None)
        if not proc:
            return
        try:
            self._send('quit')
        except Exception:
            pass
        try:
            proc.terminate()
        except Exception:
            pass
        self.process = None

    def __del__(self):
        # Safe even if __init__ failed
        try:
            self.close()
        except Exception:
            pass




class EdaxOthelloPlayer:
    """
    OthelloPlayer wrapper around Edax for the alpha-zero-general OthelloGame.

    Assumptions:
      - game is an instance of OthelloGame
      - board passed to play() is the *canonical* board:
          +1 = current player's discs
          -1 = opponent's discs
           0 = empty
      - board size is 8x8 (standard Othello)
    """

    def __init__(
        self,
        game,
        edax_cmd='/home/ss21302/ダウンロード/Egaroucid_console/AttentionPointContext/source_program/othello/bin/',
        edax_args='-q -l 10',   # depth=10 example
        edax_cwd=None,
    ):
        self.game = game
        board_size = self.game.getBoardSize()
        assert board_size[0] == board_size[1], "Othello board must be square"
        self.n = board_size[0]
        assert self.n == 8, "Edax player currently assumes 8x8 board"

        self.engine = EdaxEngine(edax_dir=edax_cmd, edax_args=edax_args)

    # ---- board conversion ----

    def _board_to_edax_str(self, board: np.ndarray) -> str:
        """
        Convert canonical board (current player = +1) to Edax's 'XXXXXXXX... X' string.

        Mapping:
          +1  -> 'X' (side to move)
          -1  -> 'O'
           0  -> '-'
        Then append ' X' (space + side-to-move) at the end.
        """
        assert board.shape == (self.n, self.n)

        def to_char(x):
            if x == 1:
                return 'X'
            elif x == -1:
                return 'O'
            else:
                return '-'

        chars = []
        # alpha-zero-general stores board as [row][col], 0-based, top-left = (0,0)
        for row in range(self.n):
            for col in range(self.n):
                chars.append(to_char(board[row, col]))

        # side to move: canonical board is always "current player", map to 'X'
        chars.append(' ')
        chars.append('X')

        return ''.join(chars)

    # ---- OthelloPlayer interface ----

    def play(self, board: np.ndarray) -> int:
        """
        Given canonical board, return an action index in [0 .. n*n] as in OthelloGame.

        If there are no valid moves, returns the pass-action index (n*n).
        """
        # valid moves for canonical board (player = 1)
        valids = self.game.getValidMoves(board, 1)

        # If no legal moves, do pass
        if np.sum(valids) == 0:
            return self.game.getActionSize() - 1  # pass index = n*n

        # 1. Tell Edax about the position
        edax_pos = self._board_to_edax_str(board)
        self.engine.set_board(edax_pos)

        # 2. Ask Edax to choose a move
        move_token = self.engine.get_move_token()

        # If Edax somehow decides to pass, map to pass action
        if move_token == 'PS':
            return self.game.getActionSize() - 1

        # 3. Decode something like 'F5' -> (row, col) -> action index
        col_char, row_char = move_token[0], move_token[1]
        row = int(row_char)                   # 1..8
        col = ord(col_char) - ord('A') + 1    # 'A'->1, 'B'->2, ...

        # Convert to 0-based indices, row-major flatten
        row0 = row - 1
        col0 = col - 1
        action = row0 * self.n + col0        # same flattening as in OthelloGame

        # Sanity check: Edax's move must be legal in our env
        if valids[action] == 0:
            raise ValueError(
                f"Edax returned illegal move {move_token} (action {action}) for this position."
            )

        return action

