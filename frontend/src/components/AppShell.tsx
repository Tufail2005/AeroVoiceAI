"use client";

import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useEffect, useState, type FormEvent, type ReactNode } from "react";
import { useAuth } from "@/components/AuthProvider";

const NAV_ITEMS = [
  { href: "/dashboard", label: "Overview" },
  { href: "/agents", label: "Agents" },
  { href: "/playground", label: "Playground" },
  { href: "/sessions", label: "Sessions" },
  { href: "/analytics", label: "Analytics" },
];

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
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  useEffect(() => {
    if (!loading && configured && !session) {
      router.replace("/login");
    }
  }, [loading, configured, session, router]);

  const handleSignOut = async () => {
    setMobileMenuOpen(false);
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

  const isNavActive = (href: string) =>
    pathname === href || pathname.startsWith(`${href}/`);

  return (
    <div className="min-h-screen bg-gray-950 text-white flex flex-col lg:flex-row">
      {/* Desktop sidebar */}
      <aside className="hidden lg:flex lg:flex-col lg:w-60 lg:shrink-0 border-r border-gray-800 bg-gray-900/70 sticky top-0 h-screen">
        <div className="h-16 px-5 flex items-center border-b border-gray-800">
          <Link
            href="/dashboard"
            className="text-base font-bold font-mono tracking-tight text-white focus:outline-none focus:ring-2 focus:ring-blue-400 rounded"
          >
            AeroVoice<span className="text-blue-400">AI</span>
          </Link>
        </div>

        <nav aria-label="Main navigation" className="flex-1 p-3 space-y-1">
          {NAV_ITEMS.map((item) => {
            const active = isNavActive(item.href);
            return (
              <Link
                key={item.href}
                href={item.href}
                className={`flex items-center px-3 py-2 rounded-lg text-sm font-medium transition-colors focus:outline-none focus:ring-2 focus:ring-blue-400 ${
                  active
                    ? "bg-gray-800 text-white border border-gray-700"
                    : "text-gray-400 hover:text-white hover:bg-gray-800/50 border border-transparent"
                }`}
              >
                {item.label}
              </Link>
            );
          })}
        </nav>

        <div className="p-4 border-t border-gray-800 space-y-3">
          <div className="min-w-0">
            <p className="text-xs font-medium text-gray-200 truncate">
              {organization?.name ?? "No organization"}
            </p>
            <p className="text-[11px] text-gray-400 truncate">
              {user?.email ?? "Signed in"}
            </p>
          </div>
          <button
            type="button"
            onClick={handleSignOut}
            className="w-full px-3 py-1.5 rounded-lg text-xs font-medium border border-gray-700 text-gray-300 hover:bg-gray-800 hover:text-white transition-colors focus:outline-none focus:ring-2 focus:ring-blue-400"
          >
            Sign out
          </button>
        </div>
      </aside>

      {/* Mobile top bar */}
      <header className="lg:hidden border-b border-gray-800 bg-gray-900/95 backdrop-blur sticky top-0 z-20">
        <div className="px-4 h-14 flex items-center justify-between gap-2">
          <Link
            href="/dashboard"
            className="text-sm font-bold font-mono text-white shrink-0 focus:outline-none focus:ring-2 focus:ring-blue-400 rounded"
          >
            AeroVoice<span className="text-blue-400">AI</span>
          </Link>
          <button
            type="button"
            aria-label="Toggle navigation menu"
            aria-expanded={mobileMenuOpen}
            onClick={() => setMobileMenuOpen((v) => !v)}
            className="px-2.5 py-1.5 rounded-lg text-xs font-medium border border-gray-700 text-gray-200 hover:bg-gray-800 focus:outline-none focus:ring-2 focus:ring-blue-400"
          >
            {mobileMenuOpen ? "Close" : "Menu"}
          </button>
        </div>

        {mobileMenuOpen && (
          <nav
            aria-label="Mobile navigation"
            className="border-t border-gray-800 bg-gray-900 px-3 py-3 space-y-1"
          >
            {NAV_ITEMS.map((item) => {
              const active = isNavActive(item.href);
              return (
                <Link
                  key={item.href}
                  href={item.href}
                  onClick={() => setMobileMenuOpen(false)}
                  className={`block px-3 py-2 rounded-lg text-sm font-medium ${
                    active ? "bg-gray-800 text-white" : "text-gray-300 hover:bg-gray-800/60"
                  }`}
                >
                  {item.label}
                </Link>
              );
            })}
            <div className="pt-2 mt-2 border-t border-gray-800 flex items-center justify-between gap-2 px-3">
              <span className="text-xs text-gray-400 truncate">
                {user?.email ?? "Signed in"}
              </span>
              <button
                type="button"
                onClick={handleSignOut}
                className="px-2.5 py-1 rounded text-xs border border-gray-700 text-gray-200 hover:bg-gray-800 shrink-0"
              >
                Sign out
              </button>
            </div>
          </nav>
        )}
      </header>

      <main className="flex-1 min-w-0 w-full max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-6 sm:py-8">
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
