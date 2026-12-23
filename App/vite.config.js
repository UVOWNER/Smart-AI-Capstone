import react, { reactCompilerPreset } from '@vitejs/plugin-react'
import babel from '@rolldown/plugin-babel'
import { defineConfig } from 'vite'

// https://vite.dev/config/
export default defineConfig({
  plugins: [
    react(),
    babel({ presets: [reactCompilerPreset()] })
  ],
   server: {
    allowedHosts: [
      'https://championships-linear-questionnaire-scotia.trycloudflare.com/', // exact host
      '.trycloudflare.com', // leading dot allows all subdomains
    ],
    proxy: {
      '/api': 'http://localhost:3001',
      '/capture': 'http://localhost:3001',
      '/preview': 'http://localhost:3001',
      '/turn': 'http://localhost:3001',
      '/images': 'http://localhost:3001',
      '/report': 'http://localhost:3001',
    },
  },
   resolve: {
    alias: {
      crypto: 'crypto-browserify' // Requires npm install crypto-browserify
    }
  },
})
