import random
from enum import Enum

class Player(Enum):
    X = 'X'
    O = 'O'

class GameState:
    def __init__(self):
        self.board = [[None for _ in range(3)] for _ in range(3)]
    
    def move(self, row, col, player):
        if self.board[row][col] is not None:
            return None
        new_state = GameState()
        new_state.board = [row[:] for row in self.board]
        new_state.board[row][col] = player
        return new_state
    
    def game_over(self):
        return self.winner() is not None or all(cell is not None for row in self.board for cell in row)
    
    def winner(self):
        # Check rows and columns
        for i in range(3):
            if self.board[i][0] == self.board[i][1] == self.board[i][2] and self.board[i][0] is not None:
                return self.board[i][0]
            if self.board[0][i] == self.board[1][i] == self.board[2][i] and self.board[0][i] is not None:
                return self.board[0][i]
        # Check diagonals
        if self.board[0][0] == self.board[1][1] == self.board[2][2] and self.board[0][0] is not None:
            return self.board[0][0]
        if self.board[0][2] == self.board[1][1] == self.board[2][0] and self.board[0][2] is not None:
            return self.board[0][2]
        return None
    
    def is_empty(self):
        return all(cell is None for row in self.board for cell in row)
    
    def __str__(self):
        return '\n'.join([' '.join([cell.value if cell else '.' for cell in row]) for row in self.board])

class TicTacToeSolver:
    def find_best_move(self, state, player):
        if state.is_empty():
            empty_spots = [(i, j) for i in range(3) for j in range(3)]
            return random.choice(empty_spots)

        best_value = float('-inf')
        best_move = None
        
        for row in range(3):
            for col in range(3):
                if state.board[row][col] is None:
                    next_state = state.move(row, col, player)
                    move_value = self.minimax(next_state, False, player)
                    
                    if move_value > best_value:
                        best_value = move_value
                        best_move = (row, col)
        
        return best_move

    def minimax(self, state, is_maximizing, player):
        if state.game_over():
            winner = state.winner()
            if winner == player:
                return 1
            elif winner is None:
                return 0
            else:
                return -1
        
        if is_maximizing:
            best_value = float('-inf')
            current_player = player
        else:
            best_value = float('inf')
            current_player = Player.O if player == Player.X else Player.X
        
        for row in range(3):
            for col in range(3):
                if state.board[row][col] is None:
                    next_state = state.move(row, col, current_player)
                    value = self.minimax(next_state, not is_maximizing, player)
                    
                    if is_maximizing:
                        best_value = max(best_value, value)
                    else:
                        best_value = min(best_value, value)
        
        return best_value

def main():
    state = GameState()
    solver = TicTacToeSolver()
    current_player = Player.X
    
    moves_count = 0
    while not state.game_over():
        moves_count += 1
        move = solver.find_best_move(state, current_player)
        if move:
            state = state.move(move[0], move[1], current_player)
            print(f"Move {moves_count}: Player {current_player.value} moves to {move}")
            print(state)
            print()
        current_player = Player.O if current_player == Player.X else Player.X
    
    winner = state.winner()
    if winner:
        print(f"Winner: {winner.value}")
    else:
        print("Draw!")

if __name__ == "__main__":
    main()
