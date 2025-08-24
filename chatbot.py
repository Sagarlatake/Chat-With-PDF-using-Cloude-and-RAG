import os
import traceback
from dotenv import load_dotenv
from typing import Optional, List

from langchain.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.llms.base import LLM
from huggingface_hub import InferenceClient
from langchain.chains import RetrievalQA


load_dotenv()

# ---- Custom LLM Wrapper ----
class HuggingFaceLLM(LLM):
    def __init__(self):
        super().__init__()

        model = os.getenv('LLM_MODEL')  # e.g., mistralai/Mistral-7B-Instruct-v0.2
        hf_api_key = os.getenv("HUGGINGFACE_API_KEY")
        self._max_new_tokens = 500
        self._model = model
        self._client = InferenceClient(model=model, token=hf_api_key)

    @property
    def _llm_type(self) -> str:
        return "huggingface-llm"

    def _call(self, prompt: str, stop: Optional[List[str]] = None) -> str:
        try:
            # ✅ Use chat_completion (for instruct/chat models like Mistral, LLaMA, etc.)
            response = self._client.chat_completion(
                messages=[
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=self._max_new_tokens,
                temperature=0.7,
            )

            return response.choices[0].message["content"].strip()

        except Exception as e:
            print(f"⚠️ Error in HuggingFaceLLM: {e}")
            traceback.print_exc()
            return "Error: could not generate response."


# ---- Chatbot Pipeline ----
class chatbot():
    def __init__(self):
        load_dotenv()
        self.file_path = "./data/us_healthcare.pdf"
        self.embedding_model = os.getenv("EMBEDDING_MODEL")

    def read_pdf(self):
        loader = PyPDFLoader(self.file_path)
        documents = loader.load()
        return documents

    def text_splitter(self, documents):
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", ".", " ", ""]
        )
        chunks = splitter.split_documents(documents)
        return chunks

    def get_embeddin_model(self):
        embeddings = HuggingFaceEmbeddings(model_name=self.embedding_model)
        return embeddings

    def create_vectordb(self, chunks, embeddings):
        vector_db = FAISS.from_documents(chunks, embeddings)
        return vector_db

    def build_qa_chain(self, vectordb, llm):
        qa = RetrievalQA.from_chain_type(
            llm=llm,
            retriever=vectordb.as_retriever(),
            return_source_documents=True
        )
        return qa

    def main(self):
        # read pdf document
        documents = self.read_pdf()
        # create chunks
        chunks = self.text_splitter(documents)
        # get embeddings
        embeddings = self.get_embeddin_model()
        # create vector db
        vectordb = self.create_vectordb(chunks, embeddings)
        # get model
        llm = HuggingFaceLLM()
        # create qa chain
        qa_chain = self.build_qa_chain(vectordb, llm)

        # Example query
        query = "Summarize the key points of this PDF."
        result = qa_chain.invoke(query)

        print("\n🤖 Answer:\n", result["result"])
        print("\n📄 Source Chunks:")
        print(result)
        # for doc in result["source_documents"]:
        #     print("-", doc.page_content[:200])  # show first 200 chars


if __name__ == "__main__":
    obj = chatbot()
    obj.main()
