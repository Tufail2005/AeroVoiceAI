"use client";

import { useEffect } from "react";
import { useRouter } from "next/navigation";
import { useAuth } from "@/components/AuthProvider";

export default function Home() {
  const router = useRouter();
  const { loading, session } = useAuth();

  useEffect(() => {
    if (loading) return;
    router.replace(session ? "/dashboard" : "/login");
  }, [loading, session, router]);

  return (
    <main className="min-h-screen bg-gray-950 text-gray-300 flex items-center justify-center font-mono text-sm">
      Redirecting…
    </main>
  );
}
