// pages/result/result.js
const app = getApp()

Page({
  data: {
    result: {
      type: 'year',
      predicted_year: 0,
      confidence: 0,
      top3_predictions: [],
      is_xinhui: false,
      origin_label: '',
      xinhui_probability: 0,
      other_probability: 0,
      year: null,
      origin: null
    }
  },

  onLoad(options) {
    if (options.data) {
      try {
        const result = JSON.parse(decodeURIComponent(options.data))
        console.log('原始结果:', result)

        if (result.type === 'all') {
          // 全部识别模式
          const yearData = result.year || {}
          const originData = result.origin || {}

          // 转换年份置信度
          if (yearData.confidence) {
            yearData.confidence = (yearData.confidence * 100).toFixed(2)
          }
          // 转换top3概率
          if (yearData.top3_predictions && Array.isArray(yearData.top3_predictions)) {
            yearData.top3_predictions = yearData.top3_predictions.map(item => ({
              ...item,
              probability_percent: (item.probability * 100).toFixed(2),
              probability_value: item.probability * 100
            }))
          }
          // 转换产地置信度
          if (originData.confidence) {
            originData.confidence = (originData.confidence * 100).toFixed(2)
          }

          result.year = yearData
          result.origin = originData
          result.predicted_year = yearData.predicted_year
          result.confidence = yearData.confidence
          result.top3_predictions = yearData.top3_predictions
          result.is_xinhui = originData.is_xinhui
          result.origin_label = originData.origin_label
          result.xinhui_probability = originData.xinhui_probability
          result.other_probability = originData.other_probability

        } else if (result.type === 'origin') {
          // 产地识别模式
          result.confidence = (result.confidence * 100).toFixed(2)

        } else {
          // 年份识别模式
          result.confidence = (result.confidence * 100).toFixed(2)
          if (result.top3_predictions && Array.isArray(result.top3_predictions)) {
            result.top3_predictions = result.top3_predictions.map(item => ({
              ...item,
              probability_percent: (item.probability * 100).toFixed(2),
              probability_value: item.probability * 100
            }))
          }
        }

        this.setData({ result })
        console.log('处理后的结果:', result)
      } catch (err) {
        console.error('解析结果失败:', err)
        app.showToast('数据解析失败')
      }
    }
  },

  // 返回上一页
  goBack() {
    wx.navigateBack()
  },

  // 重新识别
  predictAgain() {
    wx.redirectTo({
      url: '/pages/index/index'
    })
  },

  // 分享功能
  onShareAppMessage() {
    const { result } = this.data
    if (result.type === 'origin') {
      return {
        title: `我识别的陈皮产地为${result.origin_label}，置信度${result.confidence}%`,
        path: '/pages/index/index'
      }
    }
    return {
      title: `我识别的陈皮是${result.predicted_year}年，置信度${result.confidence}%`,
      path: '/pages/index/index'
    }
  },

  // 分享到朋友圈
  onShareTimeline() {
    const { result } = this.data
    if (result.type === 'origin') {
      return {
        title: `陈皮产地识别：${result.origin_label}，置信度${result.confidence}%`,
        imageUrl: '/assets/share.png'
      }
    }
    return {
      title: `陈皮年份识别：${result.predicted_year}年，置信度${result.confidence}%`,
      imageUrl: '/assets/share.png'
    }
  }
})
