import string
from collections import defaultdict
from typing import List, Tuple

# Step 1: Load Dataset of Typos
def load_dataset(filename: str) -> List[Tuple[str, str]]:
    typo_data = []
    with open(filename, 'r') as file:
        for line in file:
            words = line.strip().split(':')
            correct_word = words[0].strip()
            typos = words[1].strip().split()  # Split multiple typos by whitespace
            for typo in typos:
                typo_data.append((correct_word, typo))
    return typo_data

# Step 2: Calculate Emission Probabilities
def calculate_emission_probabilities(typo_data: List[Tuple[str, str]]) -> dict:
    emission_counts = defaultdict(lambda: defaultdict(int))
    all_letters = string.ascii_lowercase

    # Count how often each correct letter is mistyped as another letter
    for correct, typo in typo_data:
        for c, t in zip(correct, typo):  # Compare each letter in the correct and typo word
            emission_counts[c][t] += 1
        for c in correct:
            emission_counts[c][c] += 1  # Increase count for the correct letter itself

    # Calculate probabilities by normalizing each letter’s emission counts
    emission_probs = {}
    for correct, typed_dict in emission_counts.items():
        total = sum(typed_dict.values())
        emission_probs[correct] = {typed: count / total for typed, count in typed_dict.items()}

    # Ensure all letters have a small default probability for unobserved transitions
    for correct in all_letters:
        if correct not in emission_probs:
            emission_probs[correct] = {c: 0.0001 for c in all_letters}
        else:
            for c in all_letters:
                if c not in emission_probs[correct]:
                    emission_probs[correct][c] = 0.0001

    return emission_probs

# Step 3: Calculate Transition Probabilities
def calculate_transition_probabilities(typo_data: List[Tuple[str, str]]) -> dict:
    transition_counts = defaultdict(lambda: defaultdict(int))
    start_counts = defaultdict(int)
    end_counts = defaultdict(int)
    all_letters = string.ascii_lowercase

    # Count transitions between letters in each correct word
    for correct, _ in typo_data:
        start_counts[correct[0]] += 1  # Count start transitions to the first letter
        end_counts[correct[-1]] += 1   # Count end transitions from the last letter
        for i in range(len(correct) - 1):
            transition_counts[correct[i]][correct[i + 1]] += 1  # Count each letter transition

    # Normalize counts to get probabilities for each letter transition
    transition_probs = {}
    total_starts = sum(start_counts.values())
    transition_probs['START'] = {letter: count / total_starts for letter, count in start_counts.items()}

    for letter, next_letters in transition_counts.items():
        total = sum(next_letters.values())
        transition_probs[letter] = {next_letter: count / total for next_letter, count in next_letters.items()}

    total_ends = sum(end_counts.values())
    transition_probs['END'] = {letter: count / total_ends for letter, count in end_counts.items()}

    # Assign small default probabilities to unobserved transitions
    for letter in all_letters:
        if letter not in transition_probs:
            transition_probs[letter] = {l: 0.0001 for l in all_letters}
        else:
            for l in all_letters:
                if l not in transition_probs[letter]:
                    transition_probs[letter][l] = 0.0001
        if 'END' not in transition_probs[letter]:
            transition_probs[letter]['END'] = 0.0001

    return transition_probs

# Step 4: Viterbi Algorithm for Spelling Correction
def viterbi(observed: str, emission_probs: dict, transition_probs: dict) -> List[str]:
    V = [{}]  # Viterbi table to store probabilities for each state at each position
    path = {}  # Path table to store the best path to each state

    # Initialize start probabilities for the first letter
    for state in emission_probs:
        V[0][state] = transition_probs['START'].get(state, 0.0001) * emission_probs[state].get(observed[0], 0.0001)
        path[state] = [state]

    # Compute probabilities for each position in the observed string
    for t in range(1, len(observed)):
        V.append({})
        new_path = {}

        for y in emission_probs:
            max_prob, best_prev_state = float("-inf"), None
            for y0 in emission_probs:
                if y0 in V[t - 1]:  # Only consider previous states with a defined probability
                    prob = V[t - 1][y0] * transition_probs.get(y0, {}).get(y, 0.0001) * emission_probs.get(y, {}).get(observed[t], 0.0001)
                    if prob > max_prob:
                        max_prob, best_prev_state = prob, y0
            if best_prev_state is not None:
                V[t][y] = max_prob
                new_path[y] = path[best_prev_state] + [y]

        path = new_path

    # Find the most probable final path
    final_states = [(V[len(observed) - 1][y] * transition_probs.get(y, {}).get('END', 0.0001), y) for y in V[len(observed) - 1]]
    prob, state = max(final_states, default=(float("-inf"), None))
    return path[state] if state is not None else []

# Helper function to correct a single word using Viterbi
def correct_spelling(word: str, emission_probs: dict, transition_probs: dict) -> str:
    corrected_sequence = viterbi(word, emission_probs, transition_probs)
    return ''.join(corrected_sequence) if corrected_sequence else word  # Return original word if no correction found

# Step 5: Take user input, split into words, and correct each using the Viterbi algorithm
def main():
    # Load the typo dataset and calculate emission and transition probabilities
    typo_dataset = load_dataset("aspell.txt")
    emission_probs = calculate_emission_probabilities(typo_dataset)
    transition_probs = calculate_transition_probabilities(typo_dataset)

    # Process user input, split by spaces, and correct each word
    user_input = input("Enter a sentence with typos: ")
    words = user_input.split()

    corrected_words = []
    for word in words:
        corrected_word = correct_spelling(word, emission_probs, transition_probs)
        corrected_words.append(corrected_word)

    # Output the corrected sentence
    corrected_sentence = ' '.join(corrected_words)
    print("Corrected Sentence:", corrected_sentence)


if __name__ == "__main__":
    main()









