"""Supabase client factory using service-role credentials (backend only)."""

from __future__ import annotations

from supabase import Client, create_client

from app.config import Settings


def get_supabase_client(settings: Settings) -> Client:
    """Create a Supabase client authenticated with the service-role key."""
    settings.validate_supabase_configured()
    return create_client(settings.SUPABASE_URL, settings.SUPABASE_SERVICE_ROLE_KEY)
