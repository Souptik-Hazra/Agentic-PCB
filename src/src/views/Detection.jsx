import { useCallback, useEffect, useRef, useState } from 'react';
import AgentFindingsPanel from './Detection/components/AgentFindingsPanel';
import AgentTabs from './Detection/components/AgentTabs';
import FileUploader from './Detection/components/FileUploader';
import ImageLightbox from './Detection/components/ImageLightbox';
import LoadingBanner from './Detection/components/LoadingBanner';
import OverallResults from './Detection/components/OverallResults';
import PageHeader from './Detection/components/PageHeader';
import PreviewCard from './Detection/components/PreviewCard';
import SectionHeader from './Detection/components/SectionHeader';
import { AGENTS, MAX_IMAGE_SIZE_BYTES, MAX_IMAGE_SIZE_MB } from './Detection/constants';
import { createInspectionCacheKey, getCachedInspection, setCachedInspection } from './Detection/utils/inspectionCache';

function parseSseEvent(rawEvent) {
  if (!rawEvent.trim()) return null;
  let eventName = 'message';
  const dataLines = [];
  for (const line of rawEvent.split(/\r?\n/)) {
    if (line.startsWith('event:')) {
      eventName = line.slice(6).trim();
    } else if (line.startsWith('data:')) {
      dataLines.push(line.slice(5).trim());
    }
  }
  if (dataLines.length === 0) return null;
  return { eventName, payload: JSON.parse(dataLines.join('\n')) };
}

export default function Detection() {
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [loading, setLoading] = useState(false);
  const [completed, setCompleted] = useState(false);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);
  const [threshold, setThreshold] = useState(0.6);
  const [activeTab, setActiveTab] = useState('trace_integrity');
  const [zoomImage, setZoomImage] = useState(null);
  const fileInputRef = useRef(null);
  const abortRef = useRef(null);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  useEffect(() => {
    return () => abortRef.current?.abort();
  }, []);

  const onSelectFile = (selectedFile) => {
    if (!selectedFile) return;
    if (selectedFile.size > MAX_IMAGE_SIZE_BYTES) {
      setError(`Image must be ${MAX_IMAGE_SIZE_MB} MB or smaller.`);
      return;
    }

    abortRef.current?.abort();
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setFile(selectedFile);
    setResult(null);
    setCompleted(false);
    setError(null);
    setPreviewUrl(URL.createObjectURL(selectedFile));
  };

  const handleCloseZoom = useCallback(() => setZoomImage(null), []);

  const handleChangeImage = () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setFile(null);
    setPreviewUrl(null);
    setResult(null);
    setCompleted(false);
    setError(null);
  };

  const handleRunDetection = async () => {
    if (!file) return;
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setLoading(true);
    setCompleted(false);
    setError(null);
    setResult(null);

    const formData = new FormData();
    formData.append('file', file);
    let streamedResult = { agent_findings: {} };

    try {
      const cacheKey = await createInspectionCacheKey(file, threshold);
      const cachedResult = getCachedInspection(cacheKey);
      if (cachedResult) {
        cachedResult.performance = {
          ...(cachedResult.performance || {}),
          cache_hit: true,
          cache_layer: 'frontend',
        };
        setResult(cachedResult);
        setCompleted(true);
        return;
      }

      let response;
      try {
        response = await fetch(`/api/detect/stream?threshold=${threshold.toFixed(2)}`, {
          method: 'POST',
          body: formData,
          signal: controller.signal,
        });
      } catch (fetchError) {
        if (fetchError.name === 'AbortError') throw fetchError;
        throw new Error(
          `Unable to connect to the backend. Start it with start_backend.bat and try again. ${fetchError.message}`
        );
      }

      if (!response.ok) {
        const errorJson = await response.json().catch(() => ({}));
        throw new Error(errorJson.detail || `Server error (${response.status})`);
      }

      if (!response.body) {
        throw new Error('Streaming is not supported by this browser.');
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';

      const applyEvent = (rawEvent) => {
        const parsed = parseSseEvent(rawEvent);
        if (!parsed) return;
        const { eventName, payload } = parsed;

        if (eventName === 'error') {
          throw new Error(payload.detail || 'Streaming detection failed.');
        }
        if (eventName === 'agent') {
          streamedResult = {
            ...streamedResult,
            agent_findings: {
              ...streamedResult.agent_findings,
              [payload.agent_key]: payload.findings,
            },
          };
          setResult((previous) => ({
            ...(previous || {}),
            agent_findings: streamedResult.agent_findings,
          }));
        } else if (eventName === 'overall') {
          streamedResult = {
            ...streamedResult,
            image_base64: payload.image_base64,
            detections: payload.detections,
          };
          setResult((previous) => ({
            ...(previous || {}),
            image_base64: payload.image_base64,
            detections: payload.detections,
          }));
        } else if (eventName === 'complete') {
          streamedResult = {
            ...streamedResult,
            final_report: payload.final_report,
            performance: payload.performance,
          };
          setResult((previous) => ({
            ...(previous || {}),
            final_report: payload.final_report,
            performance: payload.performance,
          }));
          setCompleted(true);
        }
      };

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const parts = buffer.split(/\r?\n\r?\n/);
        buffer = parts.pop() || '';
        for (const part of parts) {
          applyEvent(part);
        }
      }
      if (buffer.trim()) {
        applyEvent(buffer);
      }
      if (streamedResult.final_report) {
        const cacheKey = await createInspectionCacheKey(file, threshold);
        setCachedInspection(cacheKey, streamedResult);
      }
    } catch (requestError) {
      if (requestError.name === 'AbortError') return;
      setResult(null);
      setCompleted(false);
      setError(`Detection error: ${requestError.message}`);
    } finally {
      if (abortRef.current === controller) {
        setLoading(false);
      }
    }
  };

  const activeFindings = result?.agent_findings?.[activeTab];
  const handleThresholdChange = (value) => {
    setThreshold(value);
    setResult(null);
    setCompleted(false);
  };

  return (
    <div className="detection-page">
      <PageHeader
        threshold={threshold}
        onThresholdChange={handleThresholdChange}
        disabled={loading}
      />

      {!file && (
        <FileUploader inputRef={fileInputRef} onSelectFile={onSelectFile} />
      )}

      {previewUrl && (
        <PreviewCard
          file={file}
          previewUrl={previewUrl}
          threshold={threshold}
          loading={loading}
          onRunDetection={handleRunDetection}
          onChangeImage={handleChangeImage}
        />
      )}

      {error && <div className="st-alert-error">{error}</div>}
      {loading && <LoadingBanner />}

      <div className="section-divider" />
      <SectionHeader
        title="Specialised Agent Visualisations"
        status={completed ? '✓ Complete' : loading ? 'Analysing…' : null}
        statusColor={completed ? 'green' : 'pulse'}
      />
      <AgentTabs
        activeTab={activeTab}
        findings={result?.agent_findings}
        loading={loading}
        completed={completed}
        onSelectTab={setActiveTab}
      />
      <AgentFindingsPanel
        activeFindings={activeFindings}
        activeTab={activeTab}
        hasResult={Boolean(result)}
        loading={loading}
        completed={completed}
        onImageZoom={setZoomImage}
      />

      <OverallResults
        result={result}
        totalDefects={result?.detections?.length || 0}
        onImageZoom={setZoomImage}
      />

      <ImageLightbox image={zoomImage} onClose={handleCloseZoom} />
    </div>
  );
}
