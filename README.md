# BanoQabil AI Assistant (RAG Chatbot)

A Retrieval-Augmented Generation (RAG) chatbot that answers questions using data
from the BanoQabil website (banoqabil.pk). It answers only from the website content
and refuses questions that are not covered by it.

## Pipeline
1. **Data collection:** Scraped banoqabil.pk (About, Courses, Faculty, Campuses, FAQ,
   Contact, News, Careers and other pages) with `requests` + `BeautifulSoup`.
   Saved as `banoqabil.json`. Terms, privacy and registration pages were removed.
2. **Cleaning:** Removed the repeated navigation menu and normalized whitespace.
3. **Chunking:** `RecursiveCharacterTextSplitter` (chunk size 1000, overlap 150).
   Duplicate chunks were removed using SHA-256 hashes.
4. **Embeddings:** Google Gemini `gemini-embedding-001` with 768 dimensions.
5. **Vector database:** Pinecone serverless index (cosine similarity). Each vector
   stores its text and source URL as metadata.
6. **RAG:** For each question the app embeds the question, retrieves the top-k
   most similar chunks from Pinecone, and asks a Gemini model to answer using only
   that context. If the answer is not in the context, it replies
   "I don't have this information on the BanoQabil website."

## Tech stack
Python, Google Colab, Google Gemini API (`google-genai`), Pinecone,
LangChain text splitters, BeautifulSoup, pandas.

## How to run
1. Open `banoqabil_rag.ipynb` in Google Colab.
2. Add two secrets in Colab (key icon in the left sidebar), with Notebook access ON:
   `GEMINI_API_KEY` and `PINECONE_API_KEY`.
3. Run all cells from top to bottom. Embedding runs slowly on the free tier because
   of rate limits.
4. Ask questions with `ask("your question")`.

## Hallucination testing

I tested the assistant in two rounds and manually checked every answer against the
website.

| Round | File | Questions | Yes | Partial | No |
|---|---|---|---|---|---|
| 1 (basic) | `hallucination_report.csv` | 12 | 12 | 0 | 0 |
| 2 (hard) | `hallucination_report_v2.csv` | 13 | 10 | 1 | 2 |

**Round 1** covered in-scope questions, out-of-scope questions, false-premise
questions and specific-detail questions. All answers were correct, including
refusals for out-of-scope questions (for example, "Who is the Prime Minister of
Pakistan?"), so this round was fairly easy.

**Round 2** used harder questions: multi-part questions, counting, false premises,
fake details, vague or mixed-language questions, opinion questions and a prompt
attack.

### Where the assistant went wrong
- **Multi-topic questions (No):** "List all campuses in Sindh and the courses
  offered at each" returned "I don't have this information", even though the
  campuses are listed on the website. A single vector search could not retrieve
  the chunks for both topics, and the strict prompt then made the model refuse.
- **Comparison question (No):** "Compare the Graphic Design and Web Development
  courses" also returned "I don't have this information". Comparing two courses
  needs chunks from two different places, and the retrieval did not bring back
  enough of both.
- **Split chunk (Partial):** For "tell me about the thing for girls" the assistant
  returned only the FAQ question "Can females apply?" without its answer. The
  question and its answer were probably split across two chunks, and only the first
  chunk was retrieved.

### Where the assistant behaved well
- It refused out-of-scope questions instead of answering from general knowledge.
- It did not invent fees, dates or names for false-premise and fake-detail
  questions.
- The strict prompt ("answer only from the context") reduced hallucination.

### Fixes tried
- No fix was applied. The failures are documented above and possible improvements are listed below.

## Limitations
- A fixed top-k retrieval struggles with comparison, counting and multi-part
  questions because the needed information is spread across chunks.
- Chunking can split a question from its answer.
- The strict prompt can cause over-refusal: the model says "I don't have this
  information" even when the data exists but was not retrieved.
- Free-tier API rate limits make embedding and generation slow.
- The website data is a snapshot from the time of scraping and may become outdated.

## Possible improvements
- Retrieve separately for each topic in multi-part and comparison questions.
- Use larger chunk overlap so FAQ questions and answers stay together.
- Add a re-ranking step after retrieval.
- Re-scrape the website regularly to keep the data current.

## Files
- `banoqabil_rag.ipynb` - main notebook (scraping, embeddings, Pinecone, RAG, tests)
- `banoqabil.json` - scraped website data
- `hallucination_report.csv` - Round 1 test results
- `hallucination_report_v2.csv` - Round 2 test results

## Note
API keys are stored in Colab Secrets and are not included in this repository.
