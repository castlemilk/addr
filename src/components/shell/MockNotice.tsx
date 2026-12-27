/** On every page of the mock environment (scripts/mock), and on no other copy of addr. */
export default function MockNotice() {
  if (process.env.NEXT_PUBLIC_ADDR_MOCK!=="1") return null;
  return <p data-mock-notice="" className="pointer-events-none fixed bottom-2 left-1/2 z-[9999] -translate-x-1/2 rounded-full bg-[#ffd23f] px-3 py-1 text-xs font-semibold whitespace-nowrap text-[#1b1a3a] shadow-md">
    Mock data, all made up
  </p>;
}
