"""Role-Based Access Control (RBAC): roles, users and a permission check.

This module keeps a registry of roles and users, answers "may this user do
that" and logs every answer. It does not block anything by itself: code that
wants an operation guarded has to call ``check_permission`` first.
"""

from __future__ import annotations

from datetime import datetime


def _as_list(value) -> list:
    """A list of names from a list or a single name. A single text value is one name, not letters."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return list(value)


class Permission:
    """A granular permission."""
    READ = "read"
    WRITE = "write"
    DELETE = "delete"
    EXPORT = "export"
    ADMIN = "admin"
    PII_ACCESS = "pii_access"
    BULK_OPS = "bulk_ops"
    COMPLIANCE = "compliance"

    ALL = [READ, WRITE, DELETE, EXPORT, ADMIN, PII_ACCESS, BULK_OPS, COMPLIANCE]


class Role:
    """A named role with a set of permissions."""

    def __init__(self, name: str, permissions: list[str], description: str = ""):
        self.name = name
        self.permissions = _as_list(permissions)
        self.description = description
        self.created_at = datetime.now().isoformat()

    def has_permission(self, perm: str) -> bool:
        return perm in self.permissions or Permission.ADMIN in self.permissions

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "permissions": self.permissions,
            "description": self.description,
            "created_at": self.created_at,
        }


class User:
    """A user with assigned roles."""

    def __init__(self, user_id: str, name: str, email: str, roles: list[str] = None):
        self.user_id = user_id
        self.name = name
        self.email = email
        self.roles = _as_list(roles) or ["viewer"]
        self.created_at = datetime.now().isoformat()
        self.last_active: str | None = None

    def to_dict(self) -> dict:
        return {
            "user_id": self.user_id,
            "name": self.name,
            "email": self.email,
            "roles": self.roles,
            "created_at": self.created_at,
            "last_active": self.last_active,
        }


class RBACManager:
    """Manages roles, users, and permission checks."""

    def __init__(self):
        self.roles: dict[str, Role] = {}
        self.users: dict[str, User] = {}
        self.access_log: list[dict] = []
        self._init_default_roles()

    def _init_default_roles(self):
        """Create default role hierarchy."""
        self.roles["admin"] = Role("admin", Permission.ALL, "Full system access")
        self.roles["manager"] = Role("manager", [
            Permission.READ, Permission.WRITE, Permission.EXPORT,
            Permission.BULK_OPS, Permission.PII_ACCESS,
        ], "Data management access")
        self.roles["analyst"] = Role("analyst", [
            Permission.READ, Permission.EXPORT,
        ], "Read and export access")
        self.roles["viewer"] = Role("viewer", [
            Permission.READ,
        ], "Read-only access")
        self.roles["compliance_officer"] = Role("compliance_officer", [
            Permission.READ, Permission.COMPLIANCE, Permission.PII_ACCESS, Permission.DELETE,
        ], "Compliance and privacy operations")
        self.roles["data_engineer"] = Role("data_engineer", [
            Permission.READ, Permission.WRITE, Permission.BULK_OPS, Permission.EXPORT,
        ], "Data pipeline operations")

    def create_role(self, name: str, permissions: list[str],
                    description: str = "") -> Role:
        role = Role(name, permissions, description)
        self.roles[name] = role
        return role

    def delete_role(self, name: str) -> bool:
        if name in self.roles and name not in ("admin", "viewer"):
            del self.roles[name]
            return True
        return False

    def create_user(self, user_id: str, name: str, email: str,
                    roles: list[str] = None) -> User:
        user = User(user_id, name, email, roles)
        self.users[user_id] = user
        return user

    def assign_role(self, user_id: str, role_name: str) -> bool:
        if user_id in self.users and role_name in self.roles:
            if role_name not in self.users[user_id].roles:
                self.users[user_id].roles.append(role_name)
            return True
        return False

    def revoke_role(self, user_id: str, role_name: str) -> bool:
        if user_id in self.users:
            user = self.users[user_id]
            if role_name in user.roles:
                user.roles.remove(role_name)
                return True
        return False

    def check_permission(self, user_id: str, permission: str) -> bool:
        """Check if a user has a specific permission."""
        user = self.users.get(user_id)
        if not user:
            return False

        for role_name in user.roles:
            role = self.roles.get(role_name)
            if role and role.has_permission(permission):
                self._log_access(user_id, permission, True)
                return True

        self._log_access(user_id, permission, False)
        return False

    def get_user_permissions(self, user_id: str) -> list[str]:
        """Get all effective permissions for a user."""
        user = self.users.get(user_id)
        if not user:
            return []

        perms = set()
        for role_name in user.roles:
            role = self.roles.get(role_name)
            if role:
                perms.update(role.permissions)

        return sorted(list(perms))

    def _log_access(self, user_id: str, permission: str, granted: bool):
        self.access_log.append({
            "timestamp": datetime.now().isoformat(),
            "user_id": user_id,
            "permission": permission,
            "granted": granted,
        })

    def list_roles(self) -> list[dict]:
        return [r.to_dict() for r in self.roles.values()]

    def list_users(self) -> list[dict]:
        return [u.to_dict() for u in self.users.values()]

    def get_access_log(self, limit: int = 50) -> list[dict]:
        return self.access_log[-limit:]

    def get_stats(self) -> dict:
        return {
            "total_roles": len(self.roles),
            "total_users": len(self.users),
            "access_checks": len(self.access_log),
            "denied_count": sum(1 for a in self.access_log if not a["granted"]),
        }
