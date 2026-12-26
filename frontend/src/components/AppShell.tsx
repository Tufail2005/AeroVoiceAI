"use client";

import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useEffect, useState, type FormEvent, type ReactNode } from "react";
import { useAuth } from "@/components/AuthProvider";

export function AppShell({ children }: { children: ReactNode }) {
  const router = useRouter();
  const pathname = usePathname();
  const {
    configured,
    loading,
    session,
    user,
    organization,
    profileError,
    initializeOrganization,
    refreshProfile,
    signOut,
  } = useAuth();

  const [orgName, setOrgName] = useState("");
  const [orgSubmitting, setOrgSubmitting] = useState(false);
  const [orgError, setOrgError] = useState<string | null>(null);

  useEffect(() => {
    if (!loading && configured && !session) {
      router.replace("/login");
    }
  }, [loading, configured, session, router]);

  const handleSignOut = async () => {
    await signOut();
    router.replace("/login");
  };

  const handleCreateOrg = async (e: FormEvent) => {
    e.preventDefault();
    const trimmed = orgName.trim();
    if (!trimmed) {
      setOrgError("Please enter an organization name.");
      return;
    }
    setOrgSubmitting(true);
    setOrgError(null);
    try {
      await initializeOrganization(trimmed);
    } catch (err) {
      setOrgError(
        err instanceof Error ? err.message : "Could not create organization.",
      );
    } finally {
      setOrgSubmitting(false);
    }
  };

  if (!configured) {
    return (
      <div className="min-h-screen bg-gray-950 text-white flex items-center justify-center p-6">
        <div className="max-w-md w-full bg-gray-900 border border-gray-800 rounded-2xl p-6">
          <h1 className="text-xl font-bold text-red-400">Configuration Required</h1>
          <p className="text-sm text-gray-300 mt-2">
            Set <code className="font-mono text-gray-100">NEXT_PUBLIC_SUPABASE_URL</code> and{" "}
            <code className="font-mono text-gray-100">NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY</code>{" "}
            in <code className="font-mono text-gray-100">frontend/.env</code>.
          </p>
        </div>
      </div>
    );
  }

  if (loading || !session) {
    return (
      <div className="min-h-screen bg-gray-950 text-gray-400 flex items-center justify-center font-mono text-sm">
        Loading workspace…
      </div>
    );
  }

  const navItems = [
    { href: "/agents", label: "Agents" },
    { href: "/playground", label: "Playground" },
  ];

  return (
    <div className="min-h-screen bg-gray-950 text-white flex flex-col">
      <header className="border-b border-gray-800 bg-gray-900/90 backdrop-blur sticky top-0 z-10">
        <div className="max-w-6xl mx-auto px-3 sm:px-6 h-16 flex items-center justify-between gap-2 sm:gap-4">
          <div className="flex items-center gap-2 sm:gap-6 min-w-0">
            <Link
              href="/agents"
              className="text-sm sm:text-lg font-bold font-mono bg-linear-to-r from-blue-400 to-emerald-400 bg-clip-text text-transparent shrink-0 focus:outline-none focus:ring-2 focus:ring-blue-400 rounded"
            >
              AeroVoiceAI
            </Link>
            <nav aria-label="Main navigation" className="flex items-center gap-0.5 sm:gap-1">
              {navItems.map((item) => {
                const active =
                  pathname === item.href || pathname.startsWith(`${item.href}/`);
                return (
                  <Link
                    key={item.href}
                    href={item.href}
                    className={`px-2 sm:px-3 py-1.5 rounded-lg text-xs sm:text-sm font-medium transition-colors shrink-0 focus:outline-none focus:ring-2 focus:ring-blue-400 ${
                      active
                        ? "bg-gray-800 text-white"
                        : "text-gray-400 hover:text-white hover:bg-gray-800/60"
                    }`}
                  >
                    {item.label}
                  </Link>
                );
              })}
            </nav>
          </div>

          <div className="flex items-center gap-3 min-w-0">
            <div className="hidden sm:flex flex-col items-end leading-tight min-w-0">
              <span className="text-xs font-medium text-gray-200 truncate max-w-48">
                {organization?.name ?? "No organization"}
              </span>
              <span className="text-[11px] text-gray-400 truncate max-w-48">
                {user?.email ?? "Signed in"}
              </span>
            </div>
            <button
              type="button"
              onClick={handleSignOut}
              className="px-2.5 sm:px-3 py-1.5 rounded-lg text-xs font-medium border border-gray-700 text-gray-300 hover:bg-gray-800 hover:text-white transition-colors shrink-0 focus:outline-none focus:ring-2 focus:ring-blue-400"
            >
              Sign out
            </button>
          </div>
        </div>
      </header>

      <main className="flex-1 max-w-6xl w-full mx-auto px-4 sm:px-6 py-8">
        {profileError && (
          <div
            role="alert"
            className="mb-6 rounded-xl border border-red-500/40 bg-red-950/40 px-4 py-3 text-sm text-red-200 flex items-center justify-between gap-4"
          >
            <span>{profileError}</span>
            <button
              type="button"
              onClick={() => refreshProfile()}
              className="text-xs underline shrink-0"
            >
              Retry
            </button>
          </div>
        )}

        {!organization && !profileError ? (
          <div className="max-w-lg mx-auto bg-gray-900 border border-gray-800 rounded-2xl p-6 sm:p-8 mt-8">
            <h1 className="text-2xl font-bold text-white">Create your organization</h1>
            <p className="text-sm text-gray-400 mt-2">
              Each account manages its own isolated workspace and voice agents.
            </p>
            <form onSubmit={handleCreateOrg} className="mt-6 flex flex-col gap-4">
              <div>
                <label
                  htmlFor="org-name"
                  className="block text-sm font-medium text-gray-300 mb-1.5"
                >
                  Organization name
                </label>
                <input
                  id="org-name"
                  type="text"
                  required
                  maxLength={120}
                  value={orgName}
                  onChange={(e) => setOrgName(e.target.value)}
                  placeholder="e.g. Bright Smile Dental"
                  className="w-full rounded-xl border border-gray-700 bg-gray-950 px-3.5 py-2.5 text-sm text-white placeholder:text-gray-500 focus:border-blue-500 focus:outline-none focus:ring-2 focus:ring-blue-500/40"
                />
              </div>
              {orgError && (
                <p role="alert" className="text-sm text-red-400">
                  {orgError}
                </p>
              )}
              <button
                type="submit"
                disabled={orgSubmitting}
                className="px-4 py-2.5 rounded-xl bg-blue-600 hover:bg-blue-500 font-semibold text-sm transition-colors disabled:opacity-50 focus:outline-none focus:ring-2 focus:ring-blue-400"
              >
                {orgSubmitting ? "Creating…" : "Create organization"}
              </button>
            </form>
          </div>
        ) : (
          children
        )}
      </main>
    </div>
  );
}
