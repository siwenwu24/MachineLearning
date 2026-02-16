from __future__ import annotations  # Delays the evaluation of type annotations
from Levenshtein import distance
import collections
import sys
sys.setrecursionlimit(2000)  # Set recursion limit to 2000 to prevent recursion overflow

# WordPathNode Class to represent the path from word to word
class WordPathNode:
    def __init__(self, word: str, parent: WordPathNode = None):
        self.word = word
        self.parent = parent

    def __eq__(self, other: WordPathNode) -> bool:
        return self.word == other.word

    def __hash__(self) -> int:
        return self.word.__hash__()

    def get_path_to_root(self) -> list[str]:
        current = self
        path = []
        while current is not None:
            path.append(current.word)
            current = current.parent
        return path[::-1]  # Reverse to get the path from root to the current node

# Breadth-First Search (BFS) to find the shortest path
def find_edit_path_bfs(start_word, end_word, single_char_apart):
    queue = collections.deque([WordPathNode(start_word)])
    visited = set([start_word])

    while queue:
        current_node = queue.popleft()
        current_word = current_node.word

        if current_word == end_word:
            return current_node.get_path_to_root()

        for next_word in single_char_apart[current_word]:
            if next_word not in visited:
                visited.add(next_word)
                queue.append(WordPathNode(next_word, current_node))

    return None

# Iterative version of Depth-First Search (DFS)
def find_edit_path_dfs(start_word, end_word, single_char_apart):
    visited = set()  # Track visited nodes
    stack = [WordPathNode(start_word)]  # Use a stack to simulate recursion

    while stack:
        current_node = stack.pop()  # Pop the node from the stack
        current_word = current_node.word

        # If the end word is found, return the path from current node to the root
        if current_word == end_word:
            return current_node.get_path_to_root()

        visited.add(current_word)  # Mark the current word as visited

        # Push all unvisited neighboring words onto the stack
        for next_word in single_char_apart[current_word]:
            if next_word not in visited:
                next_node = WordPathNode(next_word, current_node)
                stack.append(next_node)

    return None  # Return None if no path is found

# A* Search using Levenshtein distance as the heuristic
def heuristic(word1, word2):
    return distance(word1, word2)

def find_edit_path_A_star_search(start_word, end_word, single_char_apart):
    open_set = []
    start_node = WordPathNode(start_word)
    open_set.append((heuristic(start_word, end_word), start_node))
    visited = set()

    while open_set:
        # Sort nodes by the heuristic cost (sort by the first element of the tuple)
        open_set.sort(key=lambda x: x[0])  # Sort by heuristic cost
        _, current_node = open_set.pop(0)  # Get the node with the lowest heuristic cost

        if current_node.word == end_word:
            return current_node.get_path_to_root()

        visited.add(current_node.word)

        # Add all unvisited neighboring words to the open set with their heuristic cost
        for next_word in single_char_apart[current_node.word]:
            if next_word not in visited:
                next_node = WordPathNode(next_word, current_node)
                cost = heuristic(next_word, end_word)
                open_set.append((cost, next_node))

    return None

# Iterative Deepening Search (IDS)
def find_edit_path_iterative_deepening(start_word, end_word, single_char_apart):
    # Depth-limited DFS helper function
    def dfs_limited(node, depth):
        if node.word == end_word:
            return node.get_path_to_root()
        if depth == 0:
            return None

        for next_word in single_char_apart[node.word]:
            next_node = WordPathNode(next_word, node)
            result = dfs_limited(next_node, depth - 1)
            if result:
                return result
        return None

    # Start with depth 0 and increase iteratively
    depth = 0

    while True:
        result = dfs_limited(WordPathNode(start_word), depth)
        if result:
            return result
        depth += 1

# Main function to handle input and execute the search algorithms
def main():
    # Get start and end words from user and ensure they have the same length
    start_word = input('Please enter the start word: ').strip()
    SIZE = len(start_word)
    end_word = input('Please enter the end word: ').strip()
    while len(end_word) != SIZE:
        end_word = input(f'Please enter an end word of length {SIZE}: ').strip()

    # Load the word dictionary and filter words by length
    dictionary = [word.strip() for word in open('words_alpha.txt', 'r').readlines()]
    dictionary_small = [word for word in dictionary if len(word) == SIZE]

    # Build the adjacency list for words that differ by one character
    single_char_apart: dict[str, set[str]] = {}
    for idx, word1 in enumerate(dictionary_small):
        single_char_apart[word1] = set()
        for word2 in dictionary_small[:idx]:
            if distance(word1, word2) == 1:
                single_char_apart[word1].add(word2)
                single_char_apart[word2].add(word1)

    # Execute BFS
    path_bfs = find_edit_path_bfs(start_word, end_word, single_char_apart)
    print("BFS Path:", path_bfs)

    # Execute DFS (iterative version)
    path_dfs = find_edit_path_dfs(start_word, end_word, single_char_apart)
    print("DFS Path:", path_dfs)

    # Execute A* Search
    path_a_star = find_edit_path_A_star_search(start_word, end_word, single_char_apart)
    print("A* Path:", path_a_star)

    # Execute Iterative Deepening Search
    path_ids = find_edit_path_iterative_deepening(start_word, end_word, single_char_apart)
    print("IDS Path:", path_ids)


if __name__ == "__main__":
    main()



