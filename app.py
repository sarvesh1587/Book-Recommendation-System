import pandas as pd
import numpy as np
import os
from dotenv import load_dotenv


from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_chroma import Chroma
from sentence_transformers import SentenceTransformer


import gradio as gr


load_dotenv()


model = SentenceTransformer("all-MiniLM-L6-v2")



class HFEmbeddings:
    def embed_documents(self, texts):
        return model.encode(texts).tolist()

    def embed_query(self, text):
        return model.encode([text])[0].tolist()



BASE_DIR = os.path.dirname(__file__)
books_path = os.path.join(BASE_DIR, "books_with_emotions.csv")

books = pd.read_csv(books_path)


books["large_thumbnail"] = books["thumbnail"].fillna("") + "&fife=w800"
books["large_thumbnail"] = np.where(
    books["thumbnail"].isna(),
    "cover-not-found.jpg",
    books["large_thumbnail"],
)


text_path = os.path.join(BASE_DIR, "tagged_description.txt")
raw_documents = TextLoader(text_path, encoding="utf-8").load()


text_splitter = CharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    separator="\n"
)

documents = text_splitter.split_documents(raw_documents)


db_books = Chroma.from_documents(documents, HFEmbeddings())



def retrieve_semantic_recommendations(
    query: str,
    category: str = None,
    tone: str = None,
    initial_top_k: int = 50,
    final_top_k: int = 16,
) -> pd.DataFrame:

    recs = db_books.similarity_search(query, k=initial_top_k)

    books_list = [
        int(rec.page_content.strip('"').split()[0])
        for rec in recs
    ]

    book_recs = books[books["isbn13"].isin(books_list)].head(initial_top_k)

    
    if category != "All":
        book_recs = book_recs[
            book_recs["simple_categories"] == category
        ].head(final_top_k)
    else:
        book_recs = book_recs.head(final_top_k)

    
    if tone != "All":
        if tone == "Happy":
            book_recs.sort_values(by="joy", ascending=False, inplace=True)
        elif tone == "Surprising":
            book_recs.sort_values(by="surprise", ascending=False, inplace=True)
        elif tone == "Angry":
            book_recs.sort_values(by="anger", ascending=False, inplace=True)
        elif tone == "Suspenseful":
            book_recs.sort_values(by="fear", ascending=False, inplace=True)
        elif tone == "Sad":
            book_recs.sort_values(by="sadness", ascending=False, inplace=True)

    return book_recs



def recommend_books(query: str, category: str, tone: str):
    recommendations = retrieve_semantic_recommendations(query, category, tone)

    results = []

    for _, row in recommendations.iterrows():
        description = str(row.get("description", ""))

        truncated_description = " ".join(description.split()[:30]) + "..."

        authors = str(row.get("authors", "Unknown"))
        authors_split = authors.split(";")

        if len(authors_split) == 2:
            authors_str = f"{authors_split[0]} and {authors_split[1]}"
        elif len(authors_split) > 2:
            authors_str = f"{', '.join(authors_split[:-1])}, and {authors_split[-1]}"
        else:
            authors_str = authors

        caption = f"{row['title']} by {authors_str}: {truncated_description}"

        results.append((row["large_thumbnail"], caption))

    return results



categories = ["All"] + sorted(books["simple_categories"].dropna().unique())
tones = ["All", "Happy", "Surprising", "Angry", "Suspenseful", "Sad"]



with gr.Blocks(theme=gr.themes.Glass()) as dashboard:
    gr.Markdown("# 📚 Semantic Book Recommender")

    with gr.Row():
        user_query = gr.Textbox(
            label="Enter book description:",
            placeholder="e.g., A story about forgiveness"
        )

        category_dropdown = gr.Dropdown(
            choices=categories,
            label="Category",
            value="All"
        )

        tone_dropdown = gr.Dropdown(
            choices=tones,
            label="Emotional Tone",
            value="All"
        )

        submit_button = gr.Button("Find Recommendations")

    gr.Markdown("## 📖 Recommendations")

    output = gr.Gallery(label="Recommended Books", columns=8, rows=2)

    submit_button.click(
        fn=recommend_books,
        inputs=[user_query, category_dropdown, tone_dropdown],
        outputs=output
    )



if __name__ == "__main__":
    dashboard.launch()