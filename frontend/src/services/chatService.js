import { API_BASE_URL, apiRequest } from '../api/client';


export async function askQuestion(question, workspaceName = null, { requestId, signal } = {}) {
  const sanitizedQuestion = (question || '').trim();
  const sanitizedWorkspaceName = (workspaceName || '').trim();
  const storedWorkspaceName = localStorage.getItem('workspace') || '';
  const effectiveWorkspaceName = storedWorkspaceName || sanitizedWorkspaceName || null;

  console.info('[chatService] askQuestion', {
    endpoint: `${API_BASE_URL}/chat`,
    requestId,
    hasQuestion: Boolean(sanitizedQuestion),
    workspaceName: sanitizedWorkspaceName || null,
    storedWorkspaceName: storedWorkspaceName || null,
    effectiveWorkspaceName,
  });

  if (!sanitizedQuestion) {
    throw new Error('Question is required');
  }

  try {
    return await apiRequest('/chat', {
      method: 'POST',
      body: {
        question: sanitizedQuestion,
        workspace_name: effectiveWorkspaceName,
      },
      timeoutMs: 100000,
      retries: 0,
      requestId,
      signal,
    });
  } catch (error) {
    console.error('[chatService] askQuestion_failed', {
      endpoint: `${API_BASE_URL}/chat`,
      requestId,
      error: error.message,
    });
    throw new Error(error.message || 'Failed to get chat response');
  }
}
