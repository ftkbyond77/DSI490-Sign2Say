// Shown while a screen's code is being fetched (first visit / slow network): the brand mark and a skeleton, not a blank page.
export default function Loading() {
  return (
    <div className="route-loading" role="status" aria-live="polite">
      <div className="rl-mark"><img src="/brand/logo-128.png" width={40} height={40} alt="" /></div>
      <div className="rl-bar"><i /></div>
      <span>กำลังโหลด Sign2Say…</span>
    </div>
  );
}
