import os
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import create_engine, Column, String, Text, ForeignKey
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import declarative_base, sessionmaker, relationship
import uuid
from pgvector.sqlalchemy import Vector

# 1. Load Environment Variables safely via Pydantic
class Settings(BaseSettings):
    database_url: str
    OPENAI_API_KEY: str
    
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

settings = Settings()

# 2. Database Connection Infrastructure
engine = create_engine(settings.database_url)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

# 3. Parent Store: Holds the high-fidelity elements (e.g. Raw Text, Markdown Tables, Image Base64)
class ParentDocument(Base):
    __tablename__ = "parent_documents"
    
    id = Column(String, primary_key=True, index=True) # Unique ID from the layout parser
    content_type = Column(String, nullable=False)     # 'text', 'table', or 'image'
    raw_content = Column(Text, nullable=False)        # High-fidelity layout data
    metadata_json = Column(Text, nullable=True)       # Stores hierarchical location, sibling IDs, etc.
    
    # Dynamic relationship to vector chunks
    child_vectors = relationship("ChildVectorSummary", back_populates="parent", cascade="all, delete-orphan")

# 4. Vector Store: Indexes the embeddings generated from text summaries of those elements
class ChildVectorSummary(Base):
    __tablename__ = "child_vector_summaries"
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4, index=True)
    parent_id = Column(String, ForeignKey("parent_documents.id", ondelete="CASCADE"), nullable=False)
    summary_text = Column(Text, nullable=False)       # The text block or VLM summary that gets embedded
    
    # 1536 dims maps to OpenAI 'text-embedding-3-small' model vector space
    embedding = Column(Vector(384), nullable=False) 
    
    parent = relationship("ParentDocument", back_populates="child_vectors")

def init_db():
    # Note: Run 'CREATE EXTENSION IF NOT EXISTS vector;' in your DB before executing this
    Base.metadata.create_all(bind=engine)
