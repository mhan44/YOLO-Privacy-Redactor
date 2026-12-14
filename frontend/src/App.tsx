
import { useEffect, useState } from 'react'

function App() {
  const [file, setFile] = useState<File | null>(null)
  const [original, setOriginal] = useState<string | null>(null)
  const [redacted, setRedacted] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    return () => {
      if (original) URL.revokeObjectURL(original)
    }
  }, [original])

  useEffect(() => {
    return () => {
      if (redacted) URL.revokeObjectURL(redacted)
    }
  }, [redacted])

  function handleFileChange(e: React.ChangeEvent<HTMLInputElement>) {
    const selected = e.target.files?.[0]
    if (!selected) return

    setFile(selected)
    setOriginal(URL.createObjectURL(selected))
    setRedacted(null)
    setError('')
  }

  async function handleRedact() {
    if (!file) return

    setLoading(true)
    setError('')

    try {
      const formData = new FormData()
      formData.append('image', file)

      const response = await fetch('/api/redact', {
        method: 'POST',
        body: formData,
      })

      if (!response.ok) {
        throw new Error(`HTTP ${response.status}`)
      }

      const blob = await response.blob()
      setRedacted(URL.createObjectURL(blob))
    } catch (err) {
      setError(
        err instanceof Error ? err.message : 'Redaction failed'
      )
    } finally {
      setLoading(false)
    }
  }

  return (
    <main>
      <h1>YOLO Privacy Redactor</h1>
      <p>Automatically blur faces and license plates.</p>

      <input
        type="file"
        accept="image/png,image/jpeg"
        onChange={handleFileChange}
      />

      <button onClick={handleRedact} disabled={!file || loading}>
        {loading ? 'Processing...' : 'Redact Image'}
      </button>

      {error && <p style={{ color: 'red' }}>{error}</p>}

      <div style={{ display: 'flex', gap: 24, flexWrap: 'wrap' }}>
        <section>
          <h2>Original</h2>
          {original && (
            <img src={original} width={350} alt="Original" />
          )}
        </section>

        <section>
          <h2>Redacted</h2>
          {redacted && (
            <img src={redacted} width={350} alt="Redacted" />
          )}
        </section>
      </div>

      {redacted && (
        <a href={redacted} download="redacted.png">
          Download Image
        </a>
      )}
    </main>
  )
}

export default App
