import json
from pathlib import Path


class SaveManager:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.data = self.load()

    def default_data(self):
        return {
            "best_scores": {},
        }

    def load(self):
        if not self.path.exists():
            data = self.default_data()
            self._write(data)
            return data

        try:
            with open(self.path, "r", encoding="utf-8") as f:
                data = json.load(f)

            if not isinstance(data, dict):
                data = self.default_data()

            if "best_scores" not in data or not isinstance(data["best_scores"], dict):
                data["best_scores"] = {}

            # 예전 버전에서 POP__Normal처럼 저장된 기록을 POP_Normal 형식으로 자동 정리
            fixed_scores = {}

            for old_key, score in data["best_scores"].items():
                new_key = old_key.replace("__", "_")

                try:
                    score = int(score)
                except Exception:
                    score = 0

                fixed_scores[new_key] = max(fixed_scores.get(new_key, 0), score)

            data["best_scores"] = fixed_scores
            self.data = data
            self.save()

            return data

        except Exception:
            data = self.default_data()
            self._write(data)
            return data

    def _write(self, data):
        self.path.parent.mkdir(parents=True, exist_ok=True)

        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def save(self):
        self._write(self.data)

    def key(self, theme_name: str, difficulty_name: str):
        return f"{theme_name}_{difficulty_name}"

    def get_best(self, theme_name: str, difficulty_name: str):
        return self.data["best_scores"].get(self.key(theme_name, difficulty_name), 0)

    def update_best(self, theme_name: str, difficulty_name: str, score: int):
        k = self.key(theme_name, difficulty_name)
        prev = self.data["best_scores"].get(k, 0)

        if score > prev:
            self.data["best_scores"][k] = int(score)
            self.save()
            return True

        return False