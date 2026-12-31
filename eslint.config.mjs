import next from 'eslint-config-next/core-web-vitals'
import nextTs from 'eslint-config-next/typescript'
import prettier from 'eslint-config-prettier'

const config = [
  {
    ignores: [
      '.next/**',
      'out/**',
      'node_modules/**',
      'lib/generated/**',
      'design/**',
      'css/ui-system/**', // 공통 디자인에서 받은 사본
      'next-env.d.ts',
    ],
  },
  ...next,
  ...nextTs,
  {
    rules: {
      '@typescript-eslint/no-explicit-any': 'off',
      '@typescript-eslint/no-unused-vars': 'off',
      '@typescript-eslint/no-require-imports': 'off',
      'react/no-unescaped-entities': 'off',
    },
  },
  prettier,
]

export default config
