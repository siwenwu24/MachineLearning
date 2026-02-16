# CS5100 HW1
# Siwen Wu
# Sep 19 2024

import numpy as np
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
        for text in texts:
            # Iterate through the text to collect n-grams and the next character
            for i in range(len(text) - n):
                ngram = text[i:i+n]  # Extract the n-gram
                next_char = text[i+n]  # Extract the next character
                ngram_counts[ngram][next_char] += 1  # Count occurrences
            
            # Add None to indicate the end of the text for the last n-gram
            final_ngram = text[-n:]
            ngram_counts[final_ngram][None] += 1  # Use None to represent the end

        # Convert counts to probabilities
        ngram_probabilities = {}
        for ngram, counter in ngram_counts.items():
            total_count = sum(counter.values())
            ngram_probabilities[ngram] = {char: count / total_count for char, count in counter.items()}
        
        return ngram_probabilities  # Return the n-gram probability model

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
            else: # If the last character is also not in the unigram model, choose a random character from the unigram model keys
                return random.choice(list(self.unigram_model.keys()))
    
        # If n-gram exists, choose the next character based on the probability
        sub_dict = self.model[ngram]
        next_chars = list(sub_dict.keys())
        probabilities = [sub_dict[char] for char in next_chars]
        return random.choices(next_chars, probabilities)[0]
    
    def generate(self, prompt, max_length):
        """
        Generates text based on the provided prompt, up to a maximum length (max_length).
        The generation stops either when the <END> marker is encountered or the maximum length is reached.
        """
        generated_text = prompt  # Initialize the generated text with the given prompt.

        # Continue generating characters until the generated text reaches max_length.
        # incase it runs a long time
        while len(generated_text) < max_length:
            next_char = self.generate_character(generated_text)  # Generate the next character based on the current text.
        
            # If the next character is None, stop generating.
            if next_char is None:
                break
        
            # Append the generated character to the generated text.
            generated_text += next_char
    
        # Return the final generated text.
        return generated_text
    

def read_texts_from_folder(folder_path):
    """
    Read all .txt files from the specified folder, process the text, and combine it into a single corpus.
    Adds None after each file to signify the end of that text.
    """
    texts = []  # List to store all the text combined
    
    # Loop through all files in the folder
    for filename in os.listdir(folder_path):
        if filename.endswith(".txt"):
            file_path = os.path.join(folder_path, filename)  # Full path to the file
            
            # Open and read the file
            with open(file_path, 'r') as file:
                text_data = file.read()
            
            # Replace newlines with spaces and convert to lowercase
            processed_text = text_data.replace('\n', ' ').lower()
            
            # Add the processed text to the list
            texts.append(processed_text)

    return texts


if __name__ == "__main__":
    folder_path = "Olivia"  # Folder path containing .txt files
    
    # Read and process all texts from the folder
    texts = read_texts_from_folder(folder_path)

    # Set the value of n 
    n = 25

    # Ask the user to input the prompt
    prompt = input("Please enter a prompt to start the text generation: ")

    # Set the maximum length of the generated text
    max_length = 100000
    
    # Create an n-gram model from the combined text
    ngram_model = CharNGramLanguageModel(n, texts)
    
    # Generate a sequence starting with the prompt
    generated_sequence = ngram_model.generate(prompt, max_length)

    # Output the generated text
    print(generated_sequence)
