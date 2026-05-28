import { memo, useMemo } from 'react';
import ChatInput from './ChatInput';

function getUrlDetails(value) {
  if (typeof value !== 'string' || !value.trim()) {
    return null;
  }

  try {
    const url = new URL(value);
    const segments = url.pathname.split('/').filter(Boolean);
    const filename = segments.length > 0 ? segments[segments.length - 1] : '';

    return {
      domain: url.hostname.replace(/^www\./, ''),
      filename,
    };
  } catch {
    return null;
  }
}

function getFilename(source, metadata, urlDetails) {
  const candidates = [
    metadata?.source_file,
    metadata?.filename,
    metadata?.file_name,
    metadata?.title,
    source,
    urlDetails?.filename,
  ];

  for (const candidate of candidates) {
    if (typeof candidate !== 'string' || !candidate.trim()) {
      continue;
    }

    const normalized = candidate.replace(/\\/g, '/');
    const segments = normalized.split('/').filter(Boolean);
    const value = segments[segments.length - 1] || normalized;
    if (value) {
      return value;
    }
  }

  return 'Source';
}

function getPageLabel(source, metadata) {
  const rawPage = source?.page
    ?? metadata?.page
    ?? metadata?.page_number
    ?? metadata?.pageNumber;

  if (rawPage === undefined || rawPage === null || rawPage === '' || rawPage === '?') {
    return null;
  }

  const pageNumber = Number(rawPage);
  if (Number.isFinite(pageNumber)) {
    return `p.${pageNumber + 1}`;
  }

  return `p.${rawPage}`;
}

function formatCitation(source, index) {
  const metadata = source?.metadata && typeof source.metadata === 'object'
    ? source.metadata
    : {};
  const sourceValue = typeof source?.source === 'string' ? source.source : '';
  const urlValue = metadata?.url || metadata?.source_url || sourceValue;
  const urlDetails = getUrlDetails(urlValue);
  const filename = getFilename(sourceValue, metadata, urlDetails);
  const domain = urlDetails?.domain || null;
  const page = getPageLabel(source, metadata);
  const parts = [filename];

  if (domain && domain !== filename) {
    parts.push(domain);
  }

  if (page) {
    parts.push(page);
  }

  return {
    id: source?.id || `${filename}-${page || 'no-page'}-${index}`,
    label: parts.join(' • '),
  };
}

function ChatArea({
  messages = [],
  input = '',
  isThinking = false,
  onInputChange,
  onSend,
}) {
  const renderedMessages = useMemo(
    () => messages.map((message, index) => ({
      id: message?.id || `message-${index}`,
      role: message?.role === 'user' ? 'user' : 'assistant',
      content: message?.content || '',
      sources: Array.isArray(message?.sources)
        ? message.sources
          .map((source, sourceIndex) => formatCitation(source, sourceIndex))
          .filter((source) => source.label)
        : [],
      isLoading: Boolean(message?.isLoading),
      isError: Boolean(message?.isError),
    })),
    [messages],
  );

  return (
    <main className="chat-area">
      <section className="messages-container" aria-label="Conversation">
        <div className="chat-thread">
          {renderedMessages.length === 0 ? (
            <span style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
              No messages yet
            </span>
          ) : renderedMessages.map((message) => (
            <article
              key={message.id}
              className={[
                'message',
                `message-${message.role}`,
                message.isLoading ? 'message-loading' : '',
                message.isError ? 'message-error' : '',
              ].filter(Boolean).join(' ')}
            >
              <div className="message-content">
                {message.isLoading ? (
                  <>
                    <p>{message.content || 'Thinking...'}</p>
                    <div className="thinking-indicator" aria-label="Thinking">
                      <span />
                      <span />
                      <span />
                    </div>
                  </>
                ) : (
                  <p>{message.content}</p>
                )}
              </div>
              {!message.isLoading && message.sources.length > 0 && (
                <div className="citation-row">
                  {message.sources.map((source) => (
                    <span key={source.id} title={source.label}>{source.label}</span>
                  ))}
                </div>
              )}
            </article>
          ))}
        </div>
      </section>

      <ChatInput
        value={input}
        isLoading={isThinking}
        onChange={onInputChange}
        onSend={onSend}
      />
    </main>
  );
}

export default memo(ChatArea);
