// pages/index/index.js
const app = getApp()

Page({
  data: {
    imagePath: '',
    loading: false,
    identifyType: 'year' // year: 年份识别, origin: 产地识别, all: 全部识别
  },

  // 选择识别类型
  selectIdentifyType(e) {
    const type = e.currentTarget.dataset.type
    this.setData({
      identifyType: type
    })
    console.log('选择识别类型:', type)
  },

  // 选择图片
  chooseImage() {
    wx.chooseMedia({
      count: 1,
      mediaType: ['image'],
      sourceType: ['album', 'camera'],
      sizeType: ['compressed'],
      success: (res) => {
        const tempFilePath = res.tempFiles[0].tempFilePath
        this.setData({
          imagePath: tempFilePath
        })
        console.log('图片选择成功:', tempFilePath)
      },
      fail: (err) => {
        console.error('图片选择失败:', err)
        app.showToast('选择图片失败')
      }
    })
  },

  // 清除图片
  clearImage() {
    this.setData({
      imagePath: ''
    })
  },

  // 预测
  predict() {
    const { imagePath, identifyType } = this.data

    if (!imagePath) {
      app.showToast('请先上传图片')
      return
    }

    this.setData({ loading: true })
    app.showLoading('正在识别...')

    // 根据识别类型选择接口
    if (identifyType === 'year') {
      this._predictYear(imagePath)
    } else if (identifyType === 'origin') {
      this._predictOrigin(imagePath)
    } else if (identifyType === 'all') {
      this._predictAll(imagePath)
    }
  },

  // 年份识别
  _predictYear(imagePath) {
    wx.uploadFile({
      url: app.globalData.serverUrl + app.globalData.predictUrl,
      filePath: imagePath,
      name: 'image',
      header: {
        'Content-Type': 'multipart/form-data'
      },
      success: (res) => {
        console.log('年份识别上传成功:', res)
        this._handlePredictResult(res, 'year')
      },
      fail: (err) => {
        console.error('上传失败:', err)
        app.showToast('网络请求失败，请检查服务器地址')
      },
      complete: () => {
        this.setData({ loading: false })
        app.hideLoading()
      }
    })
  },

  // 产地识别
  _predictOrigin(imagePath) {
    wx.uploadFile({
      url: app.globalData.serverUrl + app.globalData.predictOriginUrl,
      filePath: imagePath,
      name: 'image',
      header: {
        'Content-Type': 'multipart/form-data'
      },
      success: (res) => {
        console.log('产地识别上传成功:', res)
        this._handlePredictResult(res, 'origin')
      },
      fail: (err) => {
        console.error('上传失败:', err)
        app.showToast('网络请求失败，请检查服务器地址')
      },
      complete: () => {
        this.setData({ loading: false })
        app.hideLoading()
      }
    })
  },

  // 全部识别（先年份，再产地）
  _predictAll(imagePath) {
    let yearData = null
    let originData = null

    // 第一步：年份识别
    wx.uploadFile({
      url: app.globalData.serverUrl + app.globalData.predictUrl,
      filePath: imagePath,
      name: 'image',
      header: {
        'Content-Type': 'multipart/form-data'
      },
      success: (res) => {
        try {
          const data = JSON.parse(res.data)
          if (data.code === 200) {
            yearData = data.data
          }
        } catch (err) {
          console.error('解析年份结果失败:', err)
        }
      },
      complete: () => {
        // 第二步：产地识别
        wx.uploadFile({
          url: app.globalData.serverUrl + app.globalData.predictOriginUrl,
          filePath: imagePath,
          name: 'image',
          header: {
            'Content-Type': 'multipart/form-data'
          },
          success: (res) => {
            try {
              const data = JSON.parse(res.data)
              if (data.code === 200) {
                originData = data.data
              }
            } catch (err) {
              console.error('解析产地结果失败:', err)
            }
          },
          complete: () => {
            this.setData({ loading: false })
            app.hideLoading()

            if (yearData || originData) {
              // 跳转到结果页，传入组合数据
              const resultData = {
                type: 'all',
                year: yearData,
                origin: originData
              }
              wx.navigateTo({
                url: `/pages/result/result?data=${encodeURIComponent(JSON.stringify(resultData))}`
              })
            } else {
              app.showToast('识别失败')
            }
          }
        })
      }
    })
  },

  // 处理预测结果
  _handlePredictResult(res, type) {
    try {
      const data = JSON.parse(res.data)

      if (data.code === 200) {
        // 包装结果数据，添加类型标识
        const resultData = {
          type: type,
          ...data.data
        }
        // 预测成功，跳转到结果页
        wx.navigateTo({
          url: `/pages/result/result?data=${encodeURIComponent(JSON.stringify(resultData))}`
        })
      } else {
        app.showToast(data.error || '识别失败')
      }
    } catch (err) {
      console.error('解析响应失败:', err)
      app.showToast('服务器响应错误')
    }
  },

  // 分享功能
  onShareAppMessage() {
    return {
      title: '陈皮识别系统 - AI智能识别',
      path: '/pages/index/index'
    }
  },

  // 分享到朋友圈
  onShareTimeline() {
    return {
      title: '陈皮识别系统 - AI智能识别',
      imageUrl: '/assets/share.png'
    }
  }
})
