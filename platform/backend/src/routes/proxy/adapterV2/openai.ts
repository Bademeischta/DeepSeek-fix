import { get } from "lodash-es";
import OpenAIProvider from "openai";
import config from "@/config";
import { getObservableFetch } from "@/llm-metrics";
import type {
  CreateClientOptions,
  LLMProvider,
  LLMRequestAdapter,
  LLMResponseAdapter,
  LLMStreamAdapter,
} from "@/types";
import { MockOpenAIClient } from "../mock-openai-client";
import {
  OpenAICompatibleRequestAdapter,
  OpenAICompatibleResponseAdapter,
  OpenAICompatibleStreamAdapter,
  type OpenAiHeaders,
  type OpenAiMessages,
  type OpenAiRequest,
  type OpenAiResponse,
  type OpenAiStreamChunk,
} from "./openai-compatible";

// =============================================================================
// OPENAI ADAPTERS (INHERITED)
// =============================================================================

class OpenAIRequestAdapter extends OpenAICompatibleRequestAdapter {
  readonly provider = "openai" as const;
}

class OpenAIResponseAdapter extends OpenAICompatibleResponseAdapter {
  readonly provider = "openai" as const;
}

class OpenAIStreamAdapter extends OpenAICompatibleStreamAdapter {
  readonly provider = "openai" as const;
}

// =============================================================================
// ADAPTER FACTORY
// =============================================================================

export const openaiAdapterFactory: LLMProvider<
  OpenAiRequest,
  OpenAiResponse,
  OpenAiMessages,
  OpenAiStreamChunk,
  OpenAiHeaders
> = {
  provider: "openai",
  interactionType: "openai:chatCompletions",

  createRequestAdapter(
    request: OpenAiRequest,
  ): LLMRequestAdapter<OpenAiRequest, OpenAiMessages> {
    return new OpenAIRequestAdapter(request);
  },

  createResponseAdapter(
    response: OpenAiResponse,
  ): LLMResponseAdapter<OpenAiResponse> {
    return new OpenAIResponseAdapter(response);
  },

  createStreamAdapter(): LLMStreamAdapter<OpenAiStreamChunk, OpenAiResponse> {
    return new OpenAIStreamAdapter();
  },

  extractApiKey(headers: OpenAiHeaders): string | undefined {
    // Return the authorization header as-is (legacy behavior)
    // OpenAI SDK handles both "Bearer sk-xxx" and "sk-xxx" formats
    return headers.authorization;
  },

  getBaseUrl(): string | undefined {
    return config.llm.openai.baseUrl;
  },

  getSpanName(): string {
    return "openai.chat.completions";
  },

  createClient(
    apiKey: string | undefined,
    options?: CreateClientOptions,
  ): OpenAIProvider {
    if (options?.mockMode) {
      return new MockOpenAIClient() as unknown as OpenAIProvider;
    }

    // Use observable fetch for request duration metrics if agent is provided
    const customFetch = options?.agent
      ? getObservableFetch("openai", options.agent, options.externalAgentId)
      : undefined;

    return new OpenAIProvider({
      apiKey,
      baseURL: options?.baseUrl,
      fetch: customFetch,
    });
  },

  async execute(
    client: unknown,
    request: OpenAiRequest,
  ): Promise<OpenAiResponse> {
    const openaiClient = client as OpenAIProvider;
    return openaiClient.chat.completions.create({
      ...request,
      stream: false,
    }) as Promise<OpenAiResponse>;
  },

  async executeStream(
    client: unknown,
    request: OpenAiRequest,
  ): Promise<AsyncIterable<OpenAiStreamChunk>> {
    const openaiClient = client as OpenAIProvider;
    const stream = await openaiClient.chat.completions.create({
      ...request,
      stream: true,
      stream_options: { include_usage: true },
    });

    return {
      [Symbol.asyncIterator]: async function* () {
        for await (const chunk of stream) {
          yield chunk as OpenAiStreamChunk;
        }
      },
    };
  },

  extractErrorMessage(error: unknown): string {
    // OpenAI SDK error structure
    const openaiMessage = get(error, "error.message");
    if (typeof openaiMessage === "string") {
      return openaiMessage;
    }

    if (error instanceof Error) {
      return error.message;
    }

    return "Internal server error";
  },
};
