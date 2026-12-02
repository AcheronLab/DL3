export default function App() {
  return (
    <main className="shell">
      <section className="workspace" aria-labelledby="application-title">
        <header className="header">
          <p className="eyebrow">Research Workstation</p>
          <h1 id="application-title">DRONE LAB 3.0</h1>
        </header>

        <p className="description">
          A modular Linux-based workstation for drone research, visual perception,
          3D reconstruction, mapping, and scientific evaluation.
        </p>

        <div className="placeholder" aria-label="Research module placeholder">
          <span className="placeholder-mark" aria-hidden="true" />
          <div>
            <h2>Research modules</h2>
            <p>Dedicated modules will be integrated later.</p>
          </div>
        </div>
      </section>
    </main>
  )
}
