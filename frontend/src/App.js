import React, { useState, useRef } from "react";
import axios from "axios";
import "./App.css";

function App() {
  const [text, setText] = useState("");
  const [file, setFile] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const fileInputRef = useRef(null);

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!text && !file) {
      setResult({ error: "Please enter text or upload a file." });
      return;
    }

    setLoading(true);
    setResult(null);

    const formData = new FormData();
    if (text) formData.append("text", text);
    if (file) formData.append("file", file);

    try {
      const res = await axios.post("http://127.0.0.1:5000/analyze", formData);
      setResult(res.data);
    } catch (error) {
      setResult({
        error: error.response?.data?.error || "Something went wrong. Please try again."
      });
    } finally {
      setLoading(false);
    }
  };

  const getSentimentEmoji = (sentiment) => {
    if (!sentiment) return "";
    switch (sentiment.toLowerCase()) {
      case 'positive': return "😊";
      case 'negative': return "😞";
      case 'neutral': return "😐";
      default: return "🤔";
    }
  };

  return (
    <div className="app">
      <div className="card">
        <h1 className="title">✨ Sentiment Analyzer ✨</h1>
        <p className="subtitle">Analyze the emotional tone of your text using AI</p>

        <form onSubmit={handleSubmit} className="form">
          <div className="input-group">
            <label htmlFor="text-input" className="input-label">Enter your text:</label>
            <textarea
              id="text-input"
              className="input-text"
              placeholder="Type your text here..."
              value={text}
              onChange={(e) => setText(e.target.value)}
              maxLength={5000}
            />
            <div className="char-count">{text.length}/5000 characters</div>
          </div>

          <div className="divider"><span>or</span></div>

          <div className="input-group">
            <label className="input-label">Upload a text file:</label>
            <input
              ref={fileInputRef}
              type="file"
              className="file-input"
              onChange={(e) => setFile(e.target.files[0])}
              accept=".txt,.csv,.json"
            />
          </div>

          <button
            type="submit"
            className={`submit-btn ${loading ? 'loading' : ''}`}
            disabled={loading || (!text && !file)}
          >
            {loading ? "Analyzing..." : "✨ Analyze Sentiment"}
          </button>
        </form>

        {result && (
          <div className="result">
            <h3>Analysis Result:</h3>
            {result.error ? (
              <div className="error-message">
                <span>⚠️</span> {result.error}
              </div>
            ) : (
              <div className="sentiment-display">
                <span className="sentiment-emoji">{getSentimentEmoji(result.sentiment)}</span>
                <span className="sentiment-label">Sentiment: <strong>{result.sentiment}</strong></span>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

export default App;
