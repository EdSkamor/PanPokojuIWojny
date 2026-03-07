from pydantic import BaseModel, Field


class UserStats(BaseModel):
    learning_speed: int = Field(default=5, ge=1, le=10)
    technical_depth: int = Field(default=3, ge=1, le=10)
    curiosity_index: int = Field(default=7, ge=1, le=10)


class UserInventory(BaseModel):
    known_concepts: list[str] = Field(default_factory=list)
    mastered_algorithms: list[str] = Field(default_factory=list)


class UserQuests(BaseModel):
    long_term_goals: list[str] = Field(default_factory=list)
    current_focus: str | None = None


class UserProfile(BaseModel):
    """RPG-character-style user profile to track knowledge and learning progress."""

    name: str = "Explorer"
    level: int = 1
    experience_points: int = 0
    stats: UserStats = Field(default_factory=UserStats)
    inventory: UserInventory = Field(default_factory=UserInventory)
    quests: UserQuests = Field(default_factory=UserQuests)

    model_config = {
        "frozen": False,
    }

    def level_up(self, stat_name: str, increment: int = 1) -> bool:
        """Updates a specific stat and manages level progression."""
        if hasattr(self.stats, stat_name):
            current_val = getattr(self.stats, stat_name)
            setattr(self.stats, stat_name, min(10, current_val + increment))
            self.experience_points += 100

            # Simple level-up threshold
            if self.experience_points >= self.level * 500:
                self.level += 1
                self.experience_points = 0
                return True
        return False

    def master_concept(self, concept: str) -> bool:
        """Adds a concept to inventory and triggers potential stat boosts."""
        if concept not in self.inventory.known_concepts:
            self.inventory.known_concepts.append(concept)
            if len(self.inventory.known_concepts) % 3 == 0:
                self.level_up("learning_speed")
            return True
        return False
