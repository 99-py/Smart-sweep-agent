import apiClient from './index'
import { useAuthStore } from '@/stores/auth'
import router from '@/router'

function getApiBaseUrl() {
    return import.meta.env.VITE_API_BASE_URL ?? 'http://localhost:8000'
}

function getToken() {
    return localStorage.getItem('token')
}

function parseSseChunk(chunkText, onEvent) {
    const line = chunkText.split('\n').find(item => item.startsWith('data: '))
    if (!line) return
    const jsonText = line.replace(/^data:\s*/, '')

    try {
        const event = JSON.parse(jsonText)
        onEvent(event)
    } catch (e) {
        console.warn('SSE 事件解析失败:', jsonText, e)
    }
}

async function sendMessageStream({ query, sessionId, signal, onEvent }) {
    const token = getToken()
    const response = await fetch(`${getApiBaseUrl()}/api/chat/stream`, {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json',
            ...(token ? { Authorization: `Bearer ${token}` } : {}),
        },
        body: JSON.stringify({
            query,
            session_id: sessionId,
        }),
        signal,
    })

    if (!response.ok) {
        let message = '请求失败, 请稍后重试'

        try {
            const errorData = await response.json()
            message =
                errorData.message ||
                errorData.detail?.message ||
                errorData.detail ||
                message
        } catch {
            // 如果不是 JSON, 就保持默认错误
        }

        if (response.status === 401) {
            const authStore = useAuthStore()
            authStore.logout()
            router.push('/login')
        }

        throw new Error(message)
    }

    if (!response.body) {
        throw new Error('当前浏览器不支持流式响应')
    }

    const reader = response.body.getReader()
    const decoder = new TextDecoder('utf-8')

    let buffer = ''

    while (true) {
        const { done, value } = await reader.read()

        if (done) {
            // 读取结束时冲刷尾包缓冲，避免最后一条 SSE 事件丢失
            buffer += decoder.decode()
            if (buffer.trim()) {
                for (const part of buffer.split('\n\n')) {
                    if (part.trim()) parseSseChunk(part, onEvent)
                }
            }
            break
        }

        buffer += decoder.decode(value, { stream: true })
        const parts = buffer.split('\n\n')
        buffer = parts.pop() || ''

        for (const part of parts) {
            if (part.trim()) parseSseChunk(part, onEvent)
        }
    }
}


export default {
    sendMessage(query, sessionId = null) {
        return apiClient.post('/api/chat', { query, session_id: sessionId })
    },

    sendMessageStream,

    getSessions() {
        return apiClient.get('/api/sessions')
    },

    getMessages(sessionId) {
        return apiClient.get(`/api/session/${sessionId}/messages`)
    },

    deleteSession(sessionId) {
        return apiClient.delete(`/api/session/${sessionId}`)
    },
}
