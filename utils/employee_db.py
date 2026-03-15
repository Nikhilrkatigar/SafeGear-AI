"""
Employee Database
Simple JSON-backed store for employee metadata and track assignments.
"""

import json
import os
from typing import Dict, List, Optional

from config import EMPLOYEE_DB_PATH


class EmployeeStore:
    def __init__(self, path: str = EMPLOYEE_DB_PATH):
        self.path = path
        self._data = {"employees": [], "assignments": {}}
        self._load()

    def _load(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        if os.path.exists(self.path):
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    self._data = json.load(f)
            except Exception:
                # Fall back to empty on parse errors
                self._data = {"employees": [], "assignments": {}}
        else:
            self._save()

    def reload(self):
        self._load()

    def _save(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self._data, f, indent=2)

    def list_employees(self) -> List[Dict]:
        return list(self._data.get("employees", []))

    def get_employee(self, employee_id: str) -> Optional[Dict]:
        for e in self._data.get("employees", []):
            if str(e.get("id")) == str(employee_id):
                return e
        return None

    def upsert_employee(self, employee: Dict) -> Dict:
        if "id" not in employee:
            raise ValueError("Employee must have an 'id' field")
        emp_id = str(employee["id"])
        employees = self._data.get("employees", [])
        for i, e in enumerate(employees):
            if str(e.get("id")) == emp_id:
                employees[i] = {**e, **employee}
                self._data["employees"] = employees
                self._save()
                return employees[i]
        employees.append(employee)
        self._data["employees"] = employees
        self._save()
        return employee

    def assign_track(self, track_id: int, employee_id: str):
        self._data.setdefault("assignments", {})
        self._data["assignments"][str(track_id)] = str(employee_id)
        self._save()

    def unassign_track(self, track_id: int):
        self._data.setdefault("assignments", {})
        if str(track_id) in self._data["assignments"]:
            del self._data["assignments"][str(track_id)]
            self._save()

    def get_employee_for_track(self, track_id: int) -> Optional[Dict]:
        emp_id = self._data.get("assignments", {}).get(str(track_id))
        if emp_id is None:
            return None
        return self.get_employee(emp_id)

    def get_assignments(self) -> Dict[str, str]:
        return dict(self._data.get("assignments", {}))
