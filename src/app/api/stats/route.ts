import { NextResponse } from "next/server";
import { addressCatalogue } from "@/lib/address-catalogue";
import { getDbStats } from "@/lib/geo-engine";

export const dynamic = "force-dynamic";

export async function GET() {
  try {
    const stats = getDbStats();
    const additionalAddressCount = addressCatalogue().extra.length;
    return NextResponse.json({ ...stats, additionalAddressCount }, { headers: { "Cache-Control": "private, no-store" } });
  } catch (err: unknown) {
    return NextResponse.json(
      { error: err instanceof Error ? err.message : "Failed to retrieve stats" },
      { status: 500 }
    );
  }
}
