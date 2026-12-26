"use client";

import type { Session, User } from "@supabase/supabase-js";
import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from "react";
import { api, type Organization } from "@/lib/api";
import { getSupabaseClient, getSupabaseConfig } from "@/lib/supabase";

interface AuthContextValue {
  configured: boolean;
  loading: boolean;
  session: Session | null;
  user: User | null;
  accessToken: string | null;
  organization: Organization | null;
  profileError: string | null;
  refreshProfile: (tokenOverride?: string | null) => Promise<void>;
  initializeOrganization: (name: string) => Promise<Organization>;
  signOut: () => Promise<void>;
}

const AuthContext = createContext<AuthContextValue | null>(null);

export function AuthProvider({ children }: { children: ReactNode }) {
  const configured = getSupabaseConfig() !== null;
  const [loading, setLoading] = useState(configured);
  const [session, setSession] = useState<Session | null>(null);
  const [organization, setOrganization] = useState<Organization | null>(null);
  const [profileError, setProfileError] = useState<string | null>(null);

  const refreshProfile = useCallback(
    async (tokenOverride?: string | null) => {
      const token = tokenOverride !== undefined ? tokenOverride : session?.access_token ?? null;
      if (!token) {
        setOrganization(null);
        setProfileError(null);
        return;
      }
      try {
        const profile = await api.getMe(token);
        setOrganization(profile.organization);
        setProfileError(null);
      } catch (err) {
        setProfileError(
          err instanceof Error ? err.message : "Unable to load your account profile.",
        );
      }
    },
    [session?.access_token],
  );

  useEffect(() => {
    if (!configured) {
      return;
    }

    const supabase = getSupabaseClient();
    let mounted = true;

    supabase.auth
      .getSession()
      .then(async ({ data }) => {
        if (!mounted) return;
        setSession(data.session);
        if (data.session?.access_token) {
          await refreshProfile(data.session.access_token);
        }
      })
      .catch(() => {
        if (!mounted) return;
        setSession(null);
      })
      .finally(() => {
        if (mounted) setLoading(false);
      });

    const { data: listener } = supabase.auth.onAuthStateChange((_event, nextSession) => {
      if (!mounted) return;
      setSession(nextSession);
      if (nextSession?.access_token) {
        refreshProfile(nextSession.access_token);
      } else {
        setOrganization(null);
        setProfileError(null);
      }
    });

    return () => {
      mounted = false;
      listener.subscription.unsubscribe();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [configured]);

  const initializeOrganization = useCallback(
    async (name: string) => {
      const token = session?.access_token;
      if (!token) throw new Error("You must be signed in.");
      const org = await api.createOrganization(token, name);
      setOrganization(org);
      setProfileError(null);
      return org;
    },
    [session?.access_token],
  );

  const signOut = useCallback(async () => {
    setSession(null);
    setOrganization(null);
    setProfileError(null);
    if (!configured) return;
    try {
      const supabase = getSupabaseClient();
      await supabase.auth.signOut();
    } catch {
      // Clear local state even if remote revoke fails.
    }
  }, [configured]);

  const value = useMemo<AuthContextValue>(
    () => ({
      configured,
      loading,
      session,
      user: session?.user ?? null,
      accessToken: session?.access_token ?? null,
      organization,
      profileError,
      refreshProfile,
      initializeOrganization,
      signOut,
    }),
    [
      configured,
      loading,
      session,
      organization,
      profileError,
      refreshProfile,
      initializeOrganization,
      signOut,
    ],
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) {
    throw new Error("useAuth must be used inside AuthProvider.");
  }
  return ctx;
}
