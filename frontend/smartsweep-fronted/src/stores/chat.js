import { defineStore } from 'pinia'
import chatApi from '@/api/chat'

export const useChatStore = defineStore('chat', {
    state: () => ({
        sessions: [],                   // 会话列表
        currentSessionId: null,         // 当前会话ID
        messages: [],                   // 当前会话的消息
        isStreaming: false,             // 是否正在流式生成
        abortController: null,          // 当前流式请求的 AbortController
        activeStreamId: 0,              // 防止切换会话后旧流事件串入新会话
    }),

    getters: {
        currentSession: (state) => {
            return state.sessions.find(s => s.id === state.currentSessionId)
        },
    },

    actions: {
        stopGeneration() {
            const controller = this.abortController
            this.abortController = null
            this.isStreaming = false
            this.activeStreamId += 1

            if (controller) {
                controller.abort()
            }

            const lastMsg = this.messages[this.messages.length - 1]
            if (lastMsg && lastMsg.role === 'assistant' && lastMsg.isStreaming) {
                lastMsg.isStreaming = false
                if (!lastMsg.content) {
                    lastMsg.content = '已停止生成'
                }
            }

            if (controller) {
                this.fetchSessions().catch(() => {})
            }
        },

        // 只要用户身份变化, 就停止流并清空聊天状态
        reset() {
            this.stopGeneration()
            this.sessions = []
            this.currentSessionId = null
            this.messages = []
        },

        async fetchSessions() {
            const data = await chatApi.getSessions()
            this.sessions = data.sessions
        },

        async loadMessages(sessionId) {
            if (this.isStreaming) {
                this.stopGeneration()
            }
            const data = await chatApi.getMessages(sessionId)
            this.messages = data.messages
            this.currentSessionId = sessionId
        },

        async sendMessage(query) {
            this.messages.push({
                role: 'user',
                content: query,
                created_at: new Date().toISOString(),
            })

            const data = await chatApi.sendMessage(query, this.currentSessionId)
            this.currentSessionId = data.session_id

            this.messages.push({
                role: 'assistant',
                content: data.answer,
                created_at: new Date().toISOString(),
            })

            await this.fetchSessions()
        },

        async sendMessageStream(query) {
            if (this.isStreaming) {
                this.stopGeneration()
            }

            const streamId = ++this.activeStreamId
            const controller = new AbortController()
            this.abortController = controller
            this.isStreaming = true

            this.messages.push({
                role: 'user',
                content: query,
                created_at: new Date().toISOString(),
            })

            this.messages.push({
                role: 'assistant',
                thinking: '',
                content: '',
                isStreaming: true,
                created_at: new Date().toISOString(),
            })
            const assistantMessage = this.messages[this.messages.length - 1]

            try {
                await chatApi.sendMessageStream({
                    query,
                    sessionId: this.currentSessionId,
                    signal: controller.signal,
                    onEvent: async (event) => {
                        if (streamId !== this.activeStreamId) return

                        if (event.type === 'session') {
                            this.currentSessionId = event.session_id
                        }
                        if (event.type === 'thinking') {
                            assistantMessage.thinking += event.content || ''
                        }
                        if (event.type === 'answer') {
                            assistantMessage.content += event.content || ''
                        }
                        if (event.type === 'error') {
                            assistantMessage.content += event.message || '生成失败'
                            assistantMessage.isStreaming = false
                        }
                        if (event.type === 'done') {
                            assistantMessage.isStreaming = false
                            await this.fetchSessions()
                        }
                    },
                })
            } catch (err) {
                if (err?.name === 'AbortError' || streamId !== this.activeStreamId) {
                    assistantMessage.isStreaming = false
                    if (!assistantMessage.content) {
                        assistantMessage.content = '已停止生成'
                    }
                    return
                }
                assistantMessage.isStreaming = false
                assistantMessage.content = err?.message || '请求失败, 请稍后再试'
            } finally {
                if (streamId === this.activeStreamId) {
                    assistantMessage.isStreaming = false
                    this.isStreaming = false
                    this.abortController = null
                }
            }
        },

        async deleteSession(sessionId) {
            if (this.isStreaming && this.currentSessionId === sessionId) {
                this.stopGeneration()
            }
            await chatApi.deleteSession(sessionId)
            this.sessions = this.sessions.filter(s => s.id !== sessionId)
            if (this.currentSessionId === sessionId) {
                this.currentSessionId = null
                this.messages = []
            }
        },
    },
})
