import random
import os
from collections import defaultdict, Counter


class CharNGramLanguageModel:
    def __init__(self, n, texts):
        """
        Initialize the n-gram model with the given n and text.
        """
        self.n = n  # n-gram size
        self.texts = texts  # training datasets
        self.model = self.build_ngram_model(n=self.n)  # build the n-gram probability model
        self.unigram_model = self.build_ngram_model(n=1)  # build the unigram model for fallback

    def build_ngram_model(self, n):
        """
        Build the n-gram model by counting occurrences of each n-gram and the character that follows.
        """
        ngram_counts = defaultdict(Counter)  # Dictionary to store counts of each n-gram and the following character

        # Iterate each text
        for text in self.texts:
            # Iterate through the text to collect n-grams and the next character
            for i in range(len(text) - n):
                ngram = text[i:i + n]  # Extract the n-gram
                next_char = text[i + n]  # Extract the next character
                ngram_counts[ngram][next_char] += 1  # Count occurrences

            # Add None to indicate the end of the text for the last n-gram
            final_ngram = text[-n:]
            ngram_counts[final_ngram][None] += 1  # Use None to represent the end

        return ngram_counts  # Return the n-gram count model

    def generate_character(self, prompt):
        """
        Generate the next character based on the last n characters of the prompt.
        If the n-gram doesn't exist in the model, fall back to the unigram model.
        """
        ngram = prompt[-self.n:]  # Get the last n characters as the current n-gram

        # If the n-gram is not in the model, use the unigram model to generate a character
        if ngram not in self.model:
            last_char = ngram[-1]
            if last_char in self.unigram_model:
                sub_dict = self.unigram_model[last_char]
                next_chars = list(sub_dict.keys())
                probabilities = [sub_dict[char] for char in next_chars]
                return random.choices(next_chars, probabilities)[0]
            else:  # If the last character is also not in the unigram model, choose a random character
                return random.choice(list(self.unigram_model.keys()))

        # If n-gram exists, choose the next character based on the probability
        sub_dict = self.model[ngram]
        next_chars = list(sub_dict.keys())
        probabilities = [sub_dict[char] for char in next_chars]
        return random.choices(next_chars, probabilities)[0]

    def generate(self, prompt):
        """
        Generates text based on the provided prompt.
        The generation stops when None is encountered.
        """
        generated_text = prompt  # Initialize the generated text with the given prompt.

        while True:
            next_char = self.generate_character(generated_text)  # Generate the next character based on the current text.

            if next_char is None:  # If the next character is None, stop generating.
                break

            # Append the generated character to the generated text.
            generated_text += next_char

        return generated_text  # Return the final generated text.


class ReinforcementLearning:
    def __init__(self, model, alpha=0.7, gamma=0.99):
        """
        Initialize the ReinforcementLearning class with the given n-gram model, alpha, and gamma.
        """
        self.model = model  # CharNGramLanguageModel
        self.alpha = alpha  # Learning rate, set higher for faster updates
        self.gamma = gamma  # Discount factor, set higher to focus on future rewards

    def Q_learn(self, criteria, num_prompts=1, iterations_per_prompt=100):
        """
        Use Q-learning to train the n-gram model to generate text based on the specified criteria.
        """
        for _ in range(num_prompts):
            # Generate initial prompt
            prompt = input("Please enter a prompt: ")
            for _ in range(iterations_per_prompt):
                generated_text = self.model.generate(prompt)
                reward = criteria(generated_text)  # Calculate reward based on the generated text
                self.update_weights(generated_text, reward)

    def update_weights(self, text, reward):
        """
        Update the n-gram model's weights using Q-learning.
        """
        for i in range(len(text) - self.model.n):
            ngram = text[i:i + self.model.n]  # Get the current n-gram
            next_char = text[i + self.model.n]  # Get the next character

            # Ensure the n-gram exists in the model before proceeding
            if ngram not in self.model.model or next_char not in self.model.model[ngram]:
                continue  # Skip this n-gram if it's not in the model

            # Update rule for Q-learning
            current_weight = self.model.model[ngram][next_char]

            # Check if there are future weights available to avoid empty sequence error
            if len(self.model.model[ngram].values()) > 0:
                max_future_weight = max(self.model.model[ngram].values())  # Maximum future reward
            else:
                max_future_weight = 0  # Set a default value if no future weights are available

            new_weight = current_weight + self.alpha * (reward + self.gamma * max_future_weight - current_weight)

            # Update the weight in the model
            self.model.model[ngram][next_char] = max(0, new_weight)


def read_texts_from_folder(folder_path):
    """
    Read all .txt files from the specified folder, process the text, and combine it into a single corpus.
    """
    texts = []
    for filename in os.listdir(folder_path):
        if filename.endswith(".txt"):
            file_path = os.path.join(folder_path, filename)
            with open(file_path, 'r') as file:
                text_data = file.read().replace('\n', ' ').lower()
                texts.append(text_data)
    return texts


if __name__ == "__main__":
    folder_path = "Olivia"  # Folder path containing .txt files
    texts = read_texts_from_folder(folder_path)  # Read and process all texts

    n = 25  # n-gram size
    prompt = input("Please enter a prompt to start the text generation: ")

    # Create an n-gram model
    ngram_model = CharNGramLanguageModel(n, texts)

    # Test with initial text generation
    generated_sequence = ngram_model.generate(prompt)
    print(f"Initial generated text: {generated_sequence}")

    # Q-learning setup
    rl = ReinforcementLearning(ngram_model, alpha=0.5, gamma=0.95)
    rl.Q_learn(lambda x: -2 * len(x) + 5 * x.count("END"), num_prompts=1, iterations_per_prompt=100)

    # Generate again after Q-learning
    generated_sequence_after_qlearn = ngram_model.generate(prompt)
    print(f"Text after Q-learning: {generated_sequence_after_qlearn}")

