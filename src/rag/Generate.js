/**
 * 生成提示词
 * @param {string} question - 用户问题
 * @param {Array} context - 检索到的相关文档
 * @returns string
 */
export function generatePrompt(question, context) {
  const contextText = context.map(doc => doc.text).join('\n');
  return `基于以下参考资料回答问题：

【参考资料】
${contextText}

【问题】
${question}

【回答】
 ....
`;
}