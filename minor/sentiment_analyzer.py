# Sentiment Analyzer Project
# Author: [Your Name]
# Date: March 2026
#
# This script provides a Tkinter GUI for social media sentiment analysis using VADER.
# It supports single post analysis and batch CSV analysis with matplotlib visualization.

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import pandas as pd
import matplotlib.pyplot as plt

class SentimentAnalyzerApp:
	"""
	Main application class for Social Media Sentiment Analysis using Tkinter and VADER.
	"""
	def __init__(self, root):
		"""
		Initialize the GUI components and sentiment analyzer.
		:param root: Tkinter root window
		"""
		self.root = root
		self.root.title("Social Media Sentiment Analyzer")
		self.root.geometry("600x500")
		self.analyzer = SentimentIntensityAnalyzer()
		self._build_gui()

	def _build_gui(self):
		"""
		Build and layout all GUI widgets.
		"""
		# Title
		title = ttk.Label(self.root, text="Social Media Sentiment Analyzer", font=("Arial", 18, "bold"))
		title.pack(pady=10)

		# Text input
		self.text_input = tk.Text(self.root, height=5, font=("Arial", 12))
		self.text_input.pack(padx=20, pady=10, fill=tk.X)

		# Analyze button
		analyze_btn = ttk.Button(self.root, text="Analyze Sentiment", command=self.analyze_text)
		analyze_btn.pack(pady=5)

		# Result label
		self.result_var = tk.StringVar()
		result_label = ttk.Label(self.root, textvariable=self.result_var, font=("Arial", 12))
		result_label.pack(pady=5)

		# Separator
		ttk.Separator(self.root, orient='horizontal').pack(fill='x', pady=10)

		# CSV section
		csv_frame = ttk.Frame(self.root)
		csv_frame.pack(pady=10)
		load_csv_btn = ttk.Button(csv_frame, text="Load CSV & Show Chart", command=self.load_csv)
		load_csv_btn.pack()

		# Footer
		footer = ttk.Label(self.root, text="Developed by [Your Name] | VADER + Tkinter + Matplotlib", font=("Arial", 9))
		footer.pack(side=tk.BOTTOM, pady=5)

	def analyze_text(self):
		"""
		Analyze the sentiment of the entered text and display the result.
		"""
		text = self.text_input.get("1.0", tk.END).strip()
		if not text:
			self.result_var.set("Please enter a tweet or post.")
			return
		scores = self.analyzer.polarity_scores(text)
		compound = scores['compound']
		sentiment, percent = self._interpret_score(compound)
		self.result_var.set(f"Sentiment: {sentiment} ({percent}%)")

	def _interpret_score(self, compound):
		"""
		Convert VADER compound score to sentiment label and percentage.
		:param compound: Compound score from VADER
		:return: (sentiment label, percentage string)
		"""
		percent = int(abs(compound) * 100)
		if compound >= 0.05:
			return "Positive", percent
		elif compound <= -0.05:
			return "Negative", percent
		else:
			return "Neutral", 100 - percent

	def load_csv(self):
		"""
		Load a CSV file, analyze sentiments, and show a chart of overall results.
		"""
		file_path = filedialog.askopenfilename(
			title="Select CSV File",
			filetypes=[("CSV Files", "*.csv")]
		)
		if not file_path:
			return
		try:
			df = pd.read_csv(file_path)
		except Exception as e:
			messagebox.showerror("Error", f"Failed to read CSV: {e}")
			return
		# Try to find a column with text
		text_col = None
		for col in df.columns:
			if 'tweet' in col.lower() or 'text' in col.lower() or 'post' in col.lower():
				text_col = col
				break
		if not text_col:
			messagebox.showerror("Error", "No suitable text column found in CSV.")
			return
		sentiments = df[text_col].dropna().apply(self._get_sentiment_label)
		self._show_sentiment_chart(sentiments)

	def _get_sentiment_label(self, text):
		"""
		Get sentiment label for a single text using VADER.
		:param text: Input text
		:return: Sentiment label (Positive/Negative/Neutral)
		"""
		scores = self.analyzer.polarity_scores(str(text))
		compound = scores['compound']
		if compound >= 0.05:
			return 'Positive'
		elif compound <= -0.05:
			return 'Negative'
		else:
			return 'Neutral'

	def _show_sentiment_chart(self, sentiments):
		"""
		Display a bar and pie chart of sentiment distribution using matplotlib.
		:param sentiments: Pandas Series of sentiment labels
		"""
		counts = sentiments.value_counts()
		fig, axes = plt.subplots(1, 2, figsize=(10, 4))
		# Bar chart
		counts.plot(kind='bar', ax=axes[0], color=['green', 'red', 'gray'])
		axes[0].set_title('Sentiment Distribution (Bar)')
		axes[0].set_ylabel('Count')
		# Pie chart
		counts.plot(kind='pie', ax=axes[1], autopct='%1.1f%%', colors=['green', 'red', 'gray'])
		axes[1].set_title('Sentiment Distribution (Pie)')
		axes[1].set_ylabel('')
		plt.tight_layout()
		plt.show()


def main():
	"""
	Entry point for the application.
	"""
	root = tk.Tk()
	app = SentimentAnalyzerApp(root)
	root.mainloop()


if __name__ == "__main__":
	main()
