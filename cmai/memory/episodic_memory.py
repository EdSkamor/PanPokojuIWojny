import datetime

from sqlalchemy import Column, DateTime, Integer, String, Text, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

Base = declarative_base()


class Message(Base):
    """SQL schema for interaction history."""

    __tablename__ = "messages"

    id = Column(Integer, primary_key=True)
    message_id = Column(
        String(100),
        unique=True,
        index=True,
    )  # Unique identifier for external reference
    session_id = Column(String(50), index=True)
    role = Column(String(20))  # e.g., 'user', 'speaker', 'critic'
    content = Column(Text)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)
    metadata_json = Column(Text, nullable=True)  # Stored as JSON string

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)


class EpisodicMemory:
    """Handles storage and retrieval of interaction history via SQLAlchemy."""

    def __init__(self, db_url: str = "sqlite:///cmai/memory/episodic.db") -> None:
        self.engine = create_engine(db_url)
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(bind=self.engine)

    def store_message(
        self,
        role: str,
        content: str,
        message_id: str | None = None,
        session_id: str = "default",
        metadata: str | None = None,
    ) -> None:
        session = self.Session()
        msg = Message(
            role=role,
            content=content,
            message_id=message_id,
            session_id=session_id,
            metadata_json=metadata,
        )
        session.add(msg)
        session.commit()
        session.close()

    def get_history(self, session_id: str = "default", limit: int = 50) -> list[Message]:
        session = self.Session()
        history = (
            session.query(Message)
            .filter_by(session_id=session_id)
            .order_by(Message.timestamp.desc())
            .limit(limit)
            .all()
        )
        # We need to reverse to keep chronological order if that's what's expected by the agent
        history.reverse()
        session.close()
        return history
