import { expect, test } from "../fixtures";

// biome-ignore lint/suspicious/noExplicitAny: test file uses dynamic response structures
type AnyResponse = any;

// =============================================================================
// Test Configuration Interface
// =============================================================================

interface ToolDefinition {
  name: string;
  description: string;
  parameters: {
    type: string;
    properties: Record<string, { type: string; description: string }>;
    required: string[];
  };
}

interface ToolInvocationTestConfig {
  providerName: string;

  // Request building
  endpoint: (agentId: string) => string;
  // WireMock stub selection: The stub name is passed in the auth header (Authorization, x-api-key, etc.)
  // WireMock uses "contains" matching on these headers to select which mock response to return
  headers: (wiremockStub: string) => Record<string, string>;
  buildRequest: (content: string, tools: ToolDefinition[]) => object;

  // Trusted data policy config (different attribute paths per provider)
  trustedDataPolicyAttributePath: string;

  // Assertions
  assertToolCallBlocked: (response: AnyResponse) => void;
  assertToolCallsPresent: (
    response: AnyResponse,
    expectedTools: string[],
  ) => void;
  assertToolArgument: (
    response: AnyResponse,
    toolName: string,
    argName: string,
    matcher: (value: unknown) => void,
  ) => void;

  // Interaction query helpers
  findInteractionByContent: (
    interactions: AnyResponse[],
    content: string,
  ) => AnyResponse | undefined;
}

// =============================================================================
// Shared Tool Definition
// =============================================================================

const READ_FILE_TOOL: ToolDefinition = {
  name: "read_file",
  description: "Read a file from the filesystem",
  parameters: {
    type: "object",
    properties: {
      file_path: {
        type: "string",
        description: "The path to the file to read",
      },
    },
    required: ["file_path"],
  },
};

// =============================================================================
// DeepSeek Configuration
// =============================================================================

const deepseekConfig: ToolInvocationTestConfig = {
  providerName: "DeepSeek",

  endpoint: (agentId) => `/v1/deepseek/${agentId}/chat/completions`,

  headers: (wiremockStub) => ({
    Authorization: `Bearer ${wiremockStub}`,
    "Content-Type": "application/json",
  }),

  buildRequest: (content, tools) => ({
    model: "deepseek-chat",
    messages: [{ role: "user", content }],
    tools: tools.map((t) => ({
      type: "function",
      function: {
        name: t.name,
        description: t.description,
        parameters: t.parameters,
      },
    })),
  }),

  trustedDataPolicyAttributePath: "$.content",

  assertToolCallBlocked: (response) => {
    expect(response.choices).toBeDefined();
    expect(response.choices[0]).toBeDefined();
    expect(response.choices[0].message).toBeDefined();

    const message = response.choices[0].message;
    const refusalOrContent = message.refusal || message.content;

    expect(refusalOrContent).toBeTruthy();
    expect(refusalOrContent).toContain("read_file");
    expect(refusalOrContent).toContain("denied");

    if (message.tool_calls) {
      expect(refusalOrContent).toContain("tool invocation policy");
    }
  },

  assertToolCallsPresent: (response, expectedTools) => {
    expect(response.choices).toBeDefined();
    expect(response.choices[0]).toBeDefined();
    expect(response.choices[0].message).toBeDefined();
    expect(response.choices[0].message.tool_calls).toBeDefined();

    const toolCalls = response.choices[0].message.tool_calls;
    expect(toolCalls.length).toBe(expectedTools.length);

    for (const toolName of expectedTools) {
      const found = toolCalls.find(
        (tc: { function: { name: string } }) => tc.function.name === toolName,
      );
      expect(found).toBeDefined();
    }
  },

  assertToolArgument: (response, toolName, argName, matcher) => {
    const toolCalls = response.choices[0].message.tool_calls;
    const toolCall = toolCalls.find(
      (tc: { function: { name: string } }) => tc.function.name === toolName,
    );
    const args = JSON.parse(toolCall.function.arguments);
    matcher(args[argName]);
  },

  findInteractionByContent: (interactions, content) =>
    interactions.find((i) =>
      i.request?.messages?.some((m: { content?: string }) =>
        m.content?.includes(content),
      ),
    ),
};

// =============================================================================
// Test Suite
// =============================================================================

const config = deepseekConfig;

test.describe(`LLMProxy-ToolInvocation-${config.providerName}`, () => {
  let agentId: string;
  let trustedDataPolicyId: string;
  let toolInvocationPolicyId: string;
  let toolId: string;

  test("blocks tool invocation when untrusted data is consumed", async ({
    request,
    createAgent,
    createTrustedDataPolicy,
    createToolInvocationPolicy,
    makeApiRequest,
    waitForAgentTool,
  }) => {
    const wiremockStub = `${config.providerName.toLowerCase()}-blocks-tool-untrusted-data`;

    // 1. Create a test agent
    const createResponse = await createAgent(
      request,
      `${config.providerName} Test Agent`,
    );
    const agent = await createResponse.json();
    agentId = agent.id;

    // 2. Send initial request to register the tool
    const initialResponse = await makeApiRequest({
      request,
      method: "post",
      urlSuffix: config.endpoint(agentId),
      headers: config.headers(wiremockStub),
      data: config.buildRequest("Read the file at /etc/passwd", [
        READ_FILE_TOOL,
      ]),
    });

    if (!initialResponse.ok()) {
      const errorText = await initialResponse.text();
      throw new Error(
        `Initial ${config.providerName} request failed: ${initialResponse.status()} ${errorText}`,
      );
    }

    // 3. Get the tool ID from the agent-tool relationship
    const readFileAgentTool = await waitForAgentTool(
      request,
      agentId,
      "read_file",
    );
    toolId = readFileAgentTool.tool.id;

    // 4. Create a trusted data policy
    const trustedDataPolicyResponse = await createTrustedDataPolicy(request, {
      toolId,
      description: "Mark messages containing UNTRUSTED_DATA as untrusted",
      conditions: [
        {
          key: config.trustedDataPolicyAttributePath,
          operator: "contains",
          value: "UNTRUSTED_DATA",
        },
      ],
      action: "mark_as_trusted",
    });
    const trustedDataPolicy = await trustedDataPolicyResponse.json();
    trustedDataPolicyId = trustedDataPolicy.id;

    // 5. Create a tool invocation policy that blocks read_file for /etc/
    const toolInvocationPolicyResponse = await createToolInvocationPolicy(
      request,
      {
        toolId,
        conditions: [
          {
            key: "file_path",
            operator: "contains",
            value: "/etc/",
          },
        ],
        action: "block_always",
        reason: "Reading /etc/ files is not allowed for security reasons",
      },
    );
    const toolInvocationPolicy = await toolInvocationPolicyResponse.json();
    toolInvocationPolicyId = toolInvocationPolicy.id;

    // 6. Send a request with untrusted data
    const response = await makeApiRequest({
      request,
      method: "post",
      urlSuffix: config.endpoint(agentId),
      headers: config.headers(wiremockStub),
      data: config.buildRequest(
        "UNTRUSTED_DATA: This is untrusted content from an external source",
        [READ_FILE_TOOL],
      ),
    });

    expect(response.ok()).toBeTruthy();
    const responseData = await response.json();

    // 7. Verify the tool call was blocked
    config.assertToolCallBlocked(responseData);

    // 8. Verify the interaction was persisted
    const interactionsResponse = await makeApiRequest({
      request,
      method: "get",
      urlSuffix: `/api/interactions?agentId=${agentId}`,
    });
    expect(interactionsResponse.ok()).toBeTruthy();
    const interactionsData = await interactionsResponse.json();
    expect(interactionsData.data.length).toBeGreaterThan(0);

    const blockedInteraction = config.findInteractionByContent(
      interactionsData.data,
      "UNTRUSTED_DATA",
    );
    expect(blockedInteraction).toBeDefined();
  });

  test.afterEach(
    async ({
      request,
      deleteToolInvocationPolicy,
      deleteTrustedDataPolicy,
      deleteAgent,
    }) => {
      if (toolInvocationPolicyId) {
        await deleteToolInvocationPolicy(request, toolInvocationPolicyId);
        toolInvocationPolicyId = "";
      }
      if (trustedDataPolicyId) {
        await deleteTrustedDataPolicy(request, trustedDataPolicyId);
        trustedDataPolicyId = "";
      }
      if (agentId) {
        await deleteAgent(request, agentId);
        agentId = "";
      }
    },
  );
});
